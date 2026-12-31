(* Every independent fault in an index or a guard is reported once, whatever
   else the model gets wrong, and a model with one is never emitted. Each case
   gives the exact list of errors. *)

let model ?(lets = "") ?(tables = "") ?(blocks = "") transitions =
  Printf.sprintf {|time_unit = 'days
dimensions { age = [low, high]  risk = [low, high]  zone = [z1, z2] }
compartments { S, I }
stratify(by = risk)
parameters {
  beta : rate in [0.01, 1.0]
  k[risk] : positive in [0.1, 10.0]
}
tables {
  rk[age] : level(risk) = [high, low]
  xs[age] : real = [5, 7]
  zs[zone] : real = [1, 2]
%s
}
%s
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * S[r]
%s
}
%s
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} tables lets
    (String.concat "\n"
       (List.mapi (Printf.sprintf "  t%d : S[low] --> I[low] @ beta * S[low] * %s") transitions))
    blocks

let render (d : Diagnostics.diagnostic) = d.code ^ " " ^ d.message

let errors (diagnostics : Diagnostics.diagnostic list) =
  List.sort compare
    (List.filter_map (fun (d : Diagnostics.diagnostic) ->
      if d.severity = Diagnostics.Error then Some (render d) else None) diagnostics)

let refused name src expected () =
  let out = Compiler.compile_outcome ~filename:"refs.camdl" src in
  Alcotest.(check (list string)) name (List.sort compare expected) (errors out.diagnostics);
  Alcotest.(check bool) (name ^ ": no model") true (out.value = None)

let no_level l d = Printf.sprintf "E263 '%s' is not a level of dimension '%s'" l d
let wrong_binder ?(table = "k") ?(axis = "risk") b d =
  Printf.sprintf "E398 %s[%s] expects level(%s) on axis %s, but '%s' has type level(%s)"
    table b axis axis b d

let several = [
  "different declarations",
    model [ "k[z1]"; "k[z1]"; "xs[nosuch]" ],
    [ no_level "z1" "risk"; no_level "z1" "risk"; no_level "nosuch" "age" ];
  "one declaration, one line",
    model [ "k[z1] * xs[nosuch] * k[low, low]" ],
    [ no_level "z1" "risk"; no_level "nosuch" "age";
      "E299 parameter 'k' expects 1 index but was given 2" ];
  "the same text twice on one line",
    model [ "k[z1] * k[z1]" ],
    [ no_level "z1" "risk"; no_level "z1" "risk" ];
]

let scopes = [
  "one of two scopes is wrong",
    model [ "sum(a in risk, k[a]) * sum(a in age, k[a])" ],
    [ wrong_binder "a" "age" ];
  "two scopes are wrong for different reasons",
    model [ "sum(a in zone, k[a]) * sum(a in age, k[a])" ],
    [ wrong_binder "a" "zone"; wrong_binder "a" "age" ];
  (* The declared name is refused where the sum is resolved, and the body is not
     judged by it. *)
  "a sum variable that takes a declared name",
    model [ "sum(k in risk, k)" ],
    [ "E283 reduction binder 'k' shadows the declared parameter 'k'" ];
  (* One source reference, read by two uses that give its index different
     meanings: an unbound name, and a binder of the wrong dimension. *)
  "a let body read under two scopes",
    model ~lets:"let f[z in zone] = zs[z] * k[q]"
      [ "sum(q in age, xs[q] * f[z1])"; "f[z1]" ],
    [ wrong_binder "q" "age"; no_level "q" "risk" ];
]

let guards =
  let sum g = model [ Printf.sprintf "sum(a in age where %s, xs[a])" g ] in
  let unknown n =
    Printf.sprintf "E217 transition 't0', sum(a in age where …): where guard \
                    references '%s', which is neither one of this declaration's \
                    index variables nor a level of any dimension" n in
  let z1 = no_level "z1" "age" in
  [ "both operands", sum "rk[z1] == rk[z2]", [ z1; no_level "z2" "age" ];
    "operands with different faults", sum "rk[z1] == rk[low, low]",
      [ z1; "E202 table 'rk' expects 1 index but was given 2" ];
    "an index and an unknown name", sum "rk[z1] == nosuch", [ z1; unknown "nosuch" ];
    "left of or", sum "rk[z1] == low or a == low", [ z1 ];
    "right of or", sum "a == low or rk[z1] == low", [ z1 ];
    "left of and", sum "rk[z1] == low and a == low", [ z1 ];
    "right of and", sum "a == low and rk[z1] == low", [ z1 ];
    "both sides of or", sum "rk[z1] == low or rk[z2] == low", [ z1; no_level "z2" "age" ];
    "both sides of and", sum "rk[z1] == low and rk[z2] == low", [ z1; no_level "z2" "age" ];
    "a guard and the body it filters",
      model [ "sum(a in age where rk[z1] == low, k[z1] * xs[a])" ],
      [ z1; no_level "z1" "risk" ];
  ]

let elsewhere = [
  "with an unrelated error",
    model [ "k[z1]"; "undeclared1" ],
    [ no_level "z1" "risk"; "E100 undeclared name 'undeclared1'" ];
  (* [N] is never read, which is a warning. *)
  "with only a warning",
    model ~lets:"let N = 3" [ "k[z1]" ], [ no_level "z1" "risk" ];
]

let unreached = [
  "an unused let", model ~lets:"let x = k[z1]" [], [ no_level "z1" "risk" ];
  "an unused let, wrong number of indices", model ~lets:"let x = k[low, high]" [],
    [ "E299 parameter 'k' expects 1 index but was given 2" ];
  "an unused indexed let", model ~lets:"let x[r in risk] = k[z1] * k[r]" [],
    [ no_level "z1" "risk" ];
  "an unused let's guard",
    model ~lets:"let x = sum(a in age where rk[z1] == high, xs[a])" [],
    [ no_level "z1" "age" ];
  "a member no level selects",
    model [ "(1 + sum(a in age where xs[a] > 100, xs[a] * k[z1]))" ],
    [ no_level "z1" "risk" ];
]

(* The compile keeps a let that nothing reads and records why it has no value.
   The faults the check before expansion cannot place, an unbound name that is
   no level, leave the model whole. *)
let test_unused_let_open_name () =
  let out = Compiler.compile_outcome ~filename:"refs.camdl"
      (model ~lets:"let x[r in risk] = k[q] * k[r]" []) in
  Alcotest.(check (list string)) "errors" [] (errors out.diagnostics);
  Alcotest.(check bool) "model" true (out.value <> None)

let with_define define src =
  let saved = !Compiler.defines and json = !Diagnostics.json_errors_mode in
  Compiler.defines := [ define ];
  Diagnostics.json_errors_mode := true;
  Fun.protect
    ~finally:(fun () -> Compiler.defines := saved; Diagnostics.json_errors_mode := json)
    (fun () -> Compiler.compile_detail_result ~filename:"refs.camdl" src)

(* A `--define` is resolved with its own list of diagnostics, which is dropped
   afterwards, so its errors reach the caller as the result. *)
let test_define () =
  let codes = function
    | Ok _ -> []
    | Error text ->
      Yojson.Safe.(Util.to_list (from_string text))
      |> List.map (fun d -> Yojson.Safe.Util.(to_string (member "code" d)))
      |> List.sort compare in
  let check name define expected =
    Alcotest.(check (list string)) name expected (codes (with_define define (model []))) in
  check "resolves" "q = sum(a in age, xs[a])" [];
  check "each fault once" "q = k[z1] + k[nosuch] + S[z1]" [ "E263"; "E263"; "E263" ];
  check "wrong binder" "q = sum(a in age, k[a])" [ "E398" ];
  check "guard" "q = sum(a in age where rk[z1] == high, xs[a])" [ "E263" ]

let cases = List.map (fun (name, src, expected) ->
  Alcotest.test_case name `Quick (refused name src expected))

let () =
  Alcotest.run "Reference_diagnostics"
    [ "several faults", cases several;
      "scopes", cases scopes;
      "guards", cases guards;
      "faults elsewhere", cases elsewhere;
      "never resolved",
        cases unreached
        @ [ Alcotest.test_case "a name only a use could bind" `Quick test_unused_let_open_name ];
      "define", [ Alcotest.test_case "--define" `Quick test_define ] ]
