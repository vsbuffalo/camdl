(* Compiler golden tests: parse+expand camdl source → match expected IR JSON *)

(* Disable dimcheck for compiler tests — these test expansion/codegen,
   not dimensional analysis. Some test models have rates that dimcheck
   can't infer (table lookups, time functions with ambiguous dimension). *)
let () = Compiler.no_dim_check := true

(** Substring check without the Str library. *)
let contains_substring ~needle s =
  let nl = String.length needle and sl = String.length s in
  if nl = 0 then true
  else if nl > sl then false
  else
    let rec loop i =
      if i > sl - nl then false
      else if String.sub s i nl = needle then true
      else loop (i + 1)
    in loop 0

(** Occurrences of [needle] in [s]. Used where the assertion is "the user sees
    exactly one of these", which the raw diagnostic list cannot answer —
    `Diagnostics` de-duplicates only in the rendered / JSON payloads. *)
let count_substring ~needle s =
  let nl = String.length needle and sl = String.length s in
  if nl = 0 then 0
  else
    let rec loop i acc =
      if i > sl - nl then acc
      else if String.sub s i nl = needle then loop (i + nl) (acc + 1)
      else loop (i + 1) acc
    in loop 0 0

let compile_expect_ok src =
  match Compiler.compile ~name:"test" src with
  | Ok m -> m
  | Error e -> Alcotest.failf "compile failed: %s" e

(** The source line of the first diagnostic carrying [code] in a
    --json-errors payload.

    Reads the line out of that diagnostic rather than searching the whole
    payload for `"line":N`: a located-diagnostic assertion is only meaningful
    if it cannot be satisfied by some other error that happens to sit on the
    same line, which is exactly the situation when a fix replaces a
    differently-coded diagnostic at a nearby span. Diagnostic JSON is
    `…"code":"E2xx","message":…,"loc":{"file":…,"line":N…`, so the first
    `"line":` after the code belongs to it. *)
let line_of_code ~code payload =
  let n = String.length payload in
  let rec find_from i needle =
    let ln = String.length needle in
    if i + ln > n then None
    else if String.sub payload i ln = needle then Some i
    else find_from (i + 1) needle
  in
  match find_from 0 (Printf.sprintf "\"code\":\"%s\"" code) with
  | None -> None
  | Some i ->
    (match find_from i "\"line\":" with
     | None -> None
     | Some j ->
       let k = j + String.length "\"line\":" in
       let rec digits e = if e < n && payload.[e] >= '0' && payload.[e] <= '9'
         then digits (e + 1) else e in
       let e = digits k in
       if e = k then None else Some (int_of_string (String.sub payload k (e - k))))
exception Compile_timed_out

(** Compile under a wall-clock cap, returning [None] if it did not finish.

    gh#492: a self-recursive `let` spun forever with zero bytes on stdout and
    stderr, so a plain assertion would have wedged the runner instead of
    failing it. Termination is the claim, so the test has to be able to
    observe non-termination. SIGALRM interrupts at the next allocation point,
    which unbounded `resolve_expr` recursion reaches immediately. *)
let compile_bounded ?(seconds = 10) ~name src =
  let prev = Sys.signal Sys.sigalrm
      (Sys.Signal_handle (fun _ -> raise Compile_timed_out)) in
  let restore () = ignore (Unix.alarm 0); Sys.set_signal Sys.sigalrm prev in
  match ignore (Unix.alarm seconds); Compiler.compile ~name src with
  | r                  -> restore (); Some r
  | exception Compile_timed_out -> restore (); None
  | exception e        -> restore (); raise e

(** Compile with JSON-diagnostics mode so the Error variant carries the
    structured error payload (codes + messages) rather than the generic
    "compilation failed" string. Then assert the given error code and a
    substring (typically a parameter/intervention name, to confirm
    diagnostics carry enough context) both appear in the payload. *)
let compile_expect_error_code ~code ~contains src =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"test_err" src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.failf "expected error %s but compile succeeded" code
  | Error e ->
    if String.length e = 0 then Alcotest.failf "error text was empty";
    (* Match the JSON `code` field, not a bare substring of the whole error.
       A hint that cross-references another code — `E514`'s says "from a .camdl
       this is E342" — otherwise satisfies `~code:"E342"` and the test passes on
       the wrong diagnostic. *)
    let code_field = Printf.sprintf "\"code\":\"%s\"" code in
    if not (contains_substring ~needle:code_field e) then
      Alcotest.failf "expected error code %s, got: %s" code e;
    if not (contains_substring ~needle:contains e) then
      Alcotest.failf "expected error to contain %S, got: %s" contains e

let golden_dir =
  (* The dune test runner sets cwd to the test's build directory
     (_build/default/test); walk up to find the ocaml/golden directory. *)
  let candidates = [
    "../../golden";          (* from _build/default/test *)
    "../golden";
    "golden";

  ] in
  List.find (fun d ->
    Sys.file_exists d && Sys.is_directory d
  ) candidates

let read_file path =
  let ic = open_in path in
  let n  = in_channel_length ic in
  let s  = Bytes.create n in
  really_input ic s 0 n;
  close_in ic;
  Bytes.to_string s

let test_golden model_name () =
  let camdl_path = Filename.concat golden_dir (model_name ^ ".camdl") in
  let ir_path    = Filename.concat golden_dir (model_name ^ ".ir.json") in
  let src = read_file camdl_path in
  (* Pass ~filename so source_dir is the golden directory; fixtures
     that reference `data/*.tsv` need this to find their data files.
     Without it, source_dir defaults to "" and reads fail against the
     test CWD. *)
  let ir = match Compiler.compile ~name:model_name ~filename:camdl_path src with
    | Ok m    -> m
    | Error e -> Alcotest.failf "compile failed: %s" e
  in
  let expected_json = read_file ir_path in
  let expected_m = match Serde.model_of_string expected_json with
    | Ok m    -> m
    | Error e -> Alcotest.failf "bad golden JSON: %s" e
  in
  if ir <> expected_m then begin
    let actual_json = Serde.model_to_string ir in
    Alcotest.failf "IR mismatch for %s\nExpected:\n%s\n\nActual:\n%s"
      model_name expected_json actual_json
  end

(* ── TableLookup flattening tests ───────────────────────────────────────────
   The IR contract requires TableLookup to carry exactly one index: the
   row-major flattened offset computed at compile time.  For a 2×2 table:
     [row 0, col 0] → 0    [row 0, col 1] → 1
     [row 1, col 0] → 2    [row 1, col 1] → 3
   These tests compile seir_age (2×2 C_age contact matrix) and walk the
   rate expressions, asserting exactly that. ──────────────────────────────── *)

let rec collect_table_lookups expr =
  let open Ir in
  match expr with
  | TableLookup (name, idxs) -> [(name, idxs)]
  | BinOp { left; right; _ } ->
    collect_table_lookups left @ collect_table_lookups right
  | UnOp  { arg; _ }         -> collect_table_lookups arg
  | Cond  { pred; then_; else_ } ->
    collect_table_lookups pred
    @ collect_table_lookups then_
    @ collect_table_lookups else_
  | Reduce terms -> List.concat_map collect_table_lookups terms
  | _ -> []

(** Run [f] with the constant-fold pass disabled, restoring the prior setting
    afterwards. The TableLookup-flattening tests below assert on the *unfolded*
    IR (the fold resolves constant-indexed lookups to literals, erasing the
    TableLookup nodes they inspect). Mirrors [with_dim_check_enabled]. *)
let with_fold_disabled f =
  let prev = !Compiler.constant_fold in
  Compiler.constant_fold := false;
  Fun.protect ~finally:(fun () -> Compiler.constant_fold := prev) f

(* Compiled with the fold OFF: these tests inspect the expander's
   TableLookup-flattening contract, which the fold would resolve away. *)
let compile_seir_age () =
  with_fold_disabled (fun () ->
    let src = read_file (Filename.concat golden_dir "seir_age.camdl") in
    match Compiler.compile ~name:"seir_age" src with
    | Ok m    -> m
    | Error e -> Alcotest.failf "seir_age compile failed: %s" e)

let find_transition (m : Ir.model) name =
  match List.find_opt (fun (t : Ir.transition) -> t.name = name) m.transitions with
  | Some t -> t
  | None   -> Alcotest.failf "transition %s not found" name

let tr_rate  (t : Ir.transition) = t.rate
let tr_name  (t : Ir.transition) = t.name

let c_age_indices (tr : Ir.transition) =
  let lookups = collect_table_lookups (tr_rate tr) in
  let indices = List.filter_map (fun (tbl, idxs) ->
    if tbl = "C_age" then
      match idxs with
      | [Ir.Const v] -> Some v
      | _            -> Alcotest.fail "C_age lookup has != 1 index"
    else None
  ) lookups in
  List.sort_uniq compare indices

(* Each TableLookup in the rate must have exactly one index. *)
let test_table_lookup_single_index () =
  let m = compile_seir_age () in
  List.iter (fun (tr : Ir.transition) ->
    let lookups = collect_table_lookups (tr_rate tr) in
    List.iter (fun (tbl, idxs) ->
      Alcotest.(check int)
        (Printf.sprintf "%s: TableLookup(%s) index count" (tr_name tr) tbl)
        1 (List.length idxs)
    ) lookups
  ) m.transitions

(* infection_child uses C_age[child,child]=0 and C_age[child,adult]=1 *)
let test_infection_child_indices () =
  let m = compile_seir_age () in
  let tr = find_transition m "infection_child" in
  Alcotest.(check (list (float 0.)))
    "infection_child C_age indices"
    [0.; 1.] (c_age_indices tr)

(* infection_adult uses C_age[adult,child]=2 and C_age[adult,adult]=3 *)
let test_infection_adult_indices () =
  let m = compile_seir_age () in
  let tr = find_transition m "infection_adult" in
  Alcotest.(check (list (float 0.)))
    "infection_adult C_age indices"
    [2.; 3.] (c_age_indices tr)

(* ── Sparse-coupling constant-fold (A/B gate, OCaml half) ─────────────────────
   `Constant_fold.fold_model` resolves constant-indexed inline-table lookups and
   drops zero-W terms from the FOI Reduce, collapsing the dense P-term spatial
   sum to its k nonzero terms. This test proves the pass *fires* at the source:
   on a sparse ring W (k neighbours per patch) the largest FOI Reduce shrinks
   from P terms to k. The byte-identical *trajectory* half lives in Rust
   (gate_constant_fold_ab). A no-op fold (dense W) would leave the term count
   unchanged and fail the strict-inequality assertion below — the guard against
   a vacuous green. *)

(** Largest Reduce term count anywhere in an expr tree. The only Reduce in a
    spatial FOI rate is the coupling sum, so this is its term count. *)
let rec max_reduce_terms (e : Ir.expr) : int =
  let open Ir in
  match e with
  | Reduce terms ->
    List.fold_left (fun acc t -> max acc (max_reduce_terms t))
      (List.length terms) terms
  | BinOp { left; right; _ } -> max (max_reduce_terms left) (max_reduce_terms right)
  | UnOp { arg; _ } -> max_reduce_terms arg
  | Cond { pred; then_; else_ } ->
    max (max_reduce_terms pred) (max (max_reduce_terms then_) (max_reduce_terms else_))
  | TableLookup (_, idxs) ->
    List.fold_left (fun acc i -> max acc (max_reduce_terms i)) 0 idxs
  | UncheckedDim { inner; _ } -> max_reduce_terms inner
  | Const _ | UnitLiteral _ | Param _ | ConstRef _ | Pop _ | PopSum _ | Time | Dt | TimeFunc _ | ForcingBasis _
  | BindingRef _ | PerEvalRef _ | Projected | ObsColumnRef _ | ObsFlowRef _ | ObsAnchor _ -> 0

let max_foi_reduce_terms (m : Ir.model) : int =
  List.fold_left (fun acc (t : Ir.transition) -> max acc (max_reduce_terms t.rate))
    0 m.transitions

(* P=4 patches, sparse ring W with k=2 neighbours each (off-diagonal cells:
   p couples to p-1 and p+1, wrapping; all other W cells are 0). The FOI uses
   the guarded form `W[p,q] * (if N[q] > 0 then I[q]/N[q] else 0)`, which makes
   the zero-W fold sound (0 * finite -> 0 in one step). The expander emits a
   dense 4-term Reduce; the fold collapses it to the 2 nonzero-W terms. *)
let sparse_ring_src = {|
    time_unit = 'days
    dimensions { patch = [p0, p1, p2, p3] }
    compartments { S, I }
    stratify(by = patch)
    parameters { beta : rate  kappa : probability in [0.0, 1.0] }
    tables {
      W[src: patch, dst: patch] : positive = [[0.0, 0.5, 0.0, 0.5],
                                              [0.5, 0.0, 0.5, 0.0],
                                              [0.0, 0.5, 0.0, 0.5],
                                              [0.5, 0.0, 0.5, 0.0]]
    }
    let N[l in patch] = S[l] + I[l]
    transitions {
      infection[l in patch] : S[l] --> I[l]
        @ beta * S[l] * (
            (if N[l] > 0 then I[l] / N[l] else 0.0)
          + kappa * sum(q in patch, W[l, q] * (if N[q] > 0 then I[q] / N[q] else 0.0))
          )
      recovery[l in patch] : I[l] --> S[l]  @ beta * I[l]
    }
    init { S_p0 = 990  I_p0 = 10 }
    simulate { from = 0 'days  to = 30 'days }
  |}

let test_constant_fold_collapses_sparse_foi_reduce () =
  (* Compile with the fold OFF so [m] is the unfolded (dense) IR; then apply
     the pass directly and compare; the default pipeline folds. *)
  let m = with_fold_disabled (fun () ->
    match Compiler.compile ~name:"sparse_ring" sparse_ring_src with
    | Ok m -> m
    | Error e -> Alcotest.failf "compile failed: %s" e)
  in
  let folded = Constant_fold.fold_model m in
  let before = max_foi_reduce_terms m in
  let after  = max_foi_reduce_terms folded in
  (* 4 patches → dense 4-term FOI Reduce before the fold. *)
  Alcotest.(check int) "dense FOI Reduce has P=4 terms before fold" 4 before;
  (* Sparse ring k=2 → 2 nonzero-W terms survive. The strict drop is the
     non-vacuity guard: a dense W (no zero cells) would leave this at 4 and
     fail here, exactly as it should. *)
  Alcotest.(check int) "fold collapses FOI Reduce to k=2 terms" 2 after;
  Alcotest.(check bool) "fold strictly shrank the FOI Reduce" true (after < before)

(* gh#1217: a sum term whose contact-matrix cell is a literal 0 is dropped
   however the term is parenthesised. `W[l, q] * I[q] / N[q]` parses as
   `(W * I) / N`; before the fix its zero cells left `0 / N` and every term
   was kept, while `W * (I / N)` folded to the k nonzero terms. *)
let sparse_ring_unguarded_src foi = Printf.sprintf {|
    time_unit = 'days
    dimensions { patch = [p0, p1, p2, p3] }
    compartments { S, I }
    stratify(by = patch)
    parameters { beta : rate }
    tables {
      W[src: patch, dst: patch] : positive = [[0.0, 0.5, 0.0, 0.5],
                                              [0.5, 0.0, 0.5, 0.0],
                                              [0.0, 0.5, 0.0, 0.5],
                                              [0.5, 0.0, 0.5, 0.0]]
    }
    let N[l in patch] = S[l] + I[l]
    transitions {
      infection[l in patch] : S[l] --> I[l] @ beta * S[l] * sum(q in patch, %s)
      recovery[l in patch] : I[l] --> S[l]  @ beta * I[l]
    }
    init { S_p0 = 990  I_p0 = 10  S_p1 = 1000  S_p2 = 1000  S_p3 = 1000 }
    simulate { from = 0 'days  to = 30 'days }
  |} foi

(* Does a division with a literal-zero numerator survive anywhere in [e]? *)
let rec zero_over_somewhere = function
  | Ir.BinOp { op = Ir.Div; left = Ir.Const 0.0; _ } -> true
  | Ir.BinOp { left; right; _ } -> zero_over_somewhere left || zero_over_somewhere right
  | Ir.UnOp { arg; _ } -> zero_over_somewhere arg
  | Ir.Reduce ts -> List.exists zero_over_somewhere ts
  | Ir.Cond { pred; then_; else_ } -> List.exists zero_over_somewhere [pred; then_; else_]
  | Ir.UncheckedDim { inner; _ } -> zero_over_somewhere inner
  | _ -> false

(* Largest Reduce anywhere in a grad map's entries. *)
let max_grad_reduce_terms (gm : Ir.grad_map) =
  List.fold_left (fun acc (_, de) ->
    match de with Ir.DEGrad e -> max acc (max_reduce_terms e) | Ir.DEUnsupported _ -> acc)
    0 gm

let test_constant_fold_drops_zero_cells_in_either_spelling () =
  let compile src = match Compiler.compile ~name:"sparse_ring_unguarded" src with
    | Ok m -> m | Error e -> Alcotest.failf "compile failed: %s" e in
  let unfolded = with_fold_disabled (fun () ->
    compile (sparse_ring_unguarded_src "W[l, q] * I[q] / N[q]")) in
  Alcotest.(check int) "dense 4-term FOI Reduce before the fold" 4
    (max_foi_reduce_terms unfolded);
  List.iter (fun foi ->
    let m = compile (sparse_ring_unguarded_src foi) in
    Alcotest.(check int) (foi ^ ": FOI Reduce keeps the k=2 nonzero terms") 2
      (max_foi_reduce_terms m);
    (* The gradients are folded alike: no 4-term sum survives in them, and
       the derivative of a zeroed term, which is not inside a sum, leaves no
       `0 / x` behind (`∂/∂I_q` of `(0 * I_q) / N_q`). *)
    List.iter (fun (t : Ir.transition) ->
      Alcotest.(check bool) (foi ^ ": " ^ t.name ^ " gradients collapsed") true
        (max_grad_reduce_terms t.rate_grad <= 2
         && max_grad_reduce_terms t.rate_state_grad <= 2);
      List.iter (fun (c, de) ->
        match de with
        | Ir.DEGrad g ->
          if zero_over_somewhere g then
            Alcotest.failf "%s: d %s / d %s keeps a 0 / x" foi t.name c
        | Ir.DEUnsupported _ -> ()) (t.rate_grad @ t.rate_state_grad))
      m.Ir.transitions)
    [ "W[l, q] * I[q] / N[q]";
      "W[l, q] * (I[q] / N[q])";
      "(W[l, q] * I[q]) / N[q]";
      "I[q] * W[l, q] / N[q]";
      "-(W[l, q] * I[q]) / N[q]" ]

(* The rule is about a sum term that holds a zero cell, not a general
   [0 / x -> 0]: a division whose numerator folds to zero is kept, so a zero
   denominator there still evaluates to the runtime's numerical error. *)
let test_constant_fold_keeps_a_zero_numerator_division () =
  let src = Printf.sprintf {|
    time_unit = 'days
    dimensions { patch = [p0, p1] }
    compartments { S, I }
    stratify(by = patch)
    parameters { beta : rate }
    tables { W[src: patch, dst: patch] : positive = [[0.0, 1.0], [1.0, 0.0]] }
    let N[l in patch] = S[l] + I[l]
    transitions {
      infection[l in patch] : S[l] --> I[l]
        @ beta * S[l] * sum(q in patch, W[l, q] * I[q] / N[q]) + beta * (0 * I[l]) / N[l]
      recovery[l in patch] : I[l] --> S[l]  @ beta * I[l]
    }
    init { S_p0 = 990  I_p0 = 10  S_p1 = 1000 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let m = match Compiler.compile ~name:"zero_numerator" src with
    | Ok m -> m | Error e -> Alcotest.failf "compile failed: %s" e in
  let t = List.find (fun (t : Ir.transition) -> t.name = "infection_p0") m.Ir.transitions in
  Alcotest.(check bool) "0 / N outside a sum is kept" true (zero_over_somewhere t.rate)

(* ── gh#439: --no-state-grad gates the WrtPop state-Jacobian emission ──────────
   The state-Jacobian (rate_state_grad / projection_state_grad) is consumed only
   by the ODE forward-sensitivity gradient; forward sim, IF2, PMMH, PF, and MH
   never read it, and on a mean-field-coupled model it is a dense one-entry-per-
   stratum map that dominates the IR. The `Compiler.no_state_grad` gate
   (set by `camdlc --no-state-grad`) drops it while leaving the dynamics [rate]
   and the parameter gradient [rate_grad] intact. With the gate off, the
   default, it is emitted. sparse_ring's `infection` couples across patches,
   so its state-Jacobian is non-empty in the baseline. *)
let test_no_state_grad_gates_state_jacobian () =
  let find_infection (m : Ir.model) =
    List.find (fun (t : Ir.transition) ->
      String.length t.name >= 9 && String.sub t.name 0 9 = "infection")
      m.Ir.transitions
  in
  let compile_ring () =
    match Compiler.compile ~name:"sparse_ring" sparse_ring_src with
    | Ok m -> m
    | Error e -> Alcotest.failf "compile failed: %s" e
  in
  Compiler.no_state_grad := false;
  let m_full = compile_ring () in
  let inf_full = find_infection m_full in
  Alcotest.(check bool) "baseline: infection rate_state_grad populated"
    true (inf_full.Ir.rate_state_grad <> []);
  Alcotest.(check bool) "baseline: infection rate_grad populated"
    true (inf_full.Ir.rate_grad <> []);
  Compiler.no_state_grad := true;
  let m_gated =
    Fun.protect ~finally:(fun () -> Compiler.no_state_grad := false) compile_ring
  in
  List.iter (fun (t : Ir.transition) ->
    Alcotest.(check bool)
      (Printf.sprintf "gated: %s rate_state_grad empty" t.name)
      true (t.Ir.rate_state_grad = []))
    m_gated.Ir.transitions;
  let inf_gated = find_infection m_gated in
  Alcotest.(check bool) "gated: infection rate_grad preserved"
    true (inf_gated.Ir.rate_grad <> []);
  Alcotest.(check bool) "gated: dynamics rate unchanged (WrtPop-only gate)"
    true (inf_gated.Ir.rate = inf_full.Ir.rate)

(* ── gh#440: beta likelihood for a continuous proportion ──────────────────────
   Parse → expand → IR: `beta(mean, concentration)` must lower to `Ir.Beta` with
   both differentiable args populated. The scorer/sampler/gradient live Rust-side
   (obs_loglik/obs_model, FD-verified there); this pins the OCaml frontend. *)
let test_beta_likelihood_compiles () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    let N = S + I
    parameters { beta : rate  phi : real in [1.0, 1000.0] }
    transitions { infection : S --> I @ beta * S * I / N }
    observations {
      positivity {
        columns       { time : time, positivity : real }
        projected     = I
        emit_schedule = every 7 'days
        positivity  ~ beta(mean = projected / N, concentration = phi)
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  match Compiler.compile ~name:"beta_test" src with
  | Error e -> Alcotest.failf "beta model must compile: %s" e
  | Ok m ->
    let beta_om =
      List.find_opt (fun (o : Ir.observation_model) ->
        match o.Ir.likelihood with Ir.Beta _ -> true | _ -> false)
        m.Ir.observations
    in
    (match beta_om with
     | Some { Ir.likelihood = Ir.Beta b; _ } ->
       Alcotest.(check bool) "beta mean arg populated"
         true (b.Ir.mean.Ir.expr <> Ir.Const 0.0);
       Alcotest.(check bool) "beta concentration arg populated"
         true (b.Ir.concentration.Ir.expr <> Ir.Const 0.0)
     | _ -> Alcotest.fail "positivity stream did not compile to Ir.Beta")

(* ── gh#272 LICM pass ─────────────────────────────────────────────────────────
   Loop-invariant code motion hoists param/table-only subexpressions out of the
   dynamics rates into `per_eval_bindings`. These pin the variant/invariant
   classification (esp. that `Dt`/`Time`/forcing/state are variant — a `Dt`
   mis-classified as invariant would freeze the integrator step and silently
   corrupt a trajectory), the cost threshold, and that the pass actually fires.
   The byte-identity soundness proof is the Rust A/B gate gate_licm_ab.rs. *)

(* Build a name → table lookup, as `Licm.licm_model` does, so `is_invariant`
   can judge a `TableLookup` on its cell bodies (gh#284). *)
let tbls_of (ts : Ir.table list) : (string, Ir.table) Hashtbl.t =
  let h = Hashtbl.create (max 1 (List.length ts)) in
  List.iter (fun (t : Ir.table) -> Hashtbl.replace h t.name t) ts;
  h

let inline_table name cells : Ir.table =
  { name; axes = []; kind = Ir.Real; values = Ir.Scalars cells; out_of_bounds = Ir.Error }

let test_licm_invariant_classification () =
  let open Ir in
  (* The two tables the kernel reads, with constant (invariant) cell bodies. *)
  let tbls = tbls_of [
    inline_table "N0" [Const 1000.0; Const 2000.0];
    inline_table "dratio" [Const 1.0; Const 2.0; Const 2.0; Const 1.0];
  ] in
  (* Param + table + const, no state/time → invariant. *)
  let kernel = BinOp { op = Mul; left = TableLookup ("N0", [Const 1.0]);
    right = UnOp { op = Exp; arg = BinOp { op = Mul;
      left = UnOp { op = Neg; arg = Param "gamma_k" };
      right = UnOp { op = Log; arg = TableLookup ("dratio", [Const 0.0; Const 1.0]) } } } } in
  Alcotest.(check bool) "param/table/const kernel is invariant" true (Licm.is_invariant tbls kernel);
  Alcotest.(check bool) "R0*gamma is invariant" true
    (Licm.is_invariant tbls (BinOp { op = Mul; left = Param "R0"; right = Param "gamma" }));
  (* The variant nodes — each must classify as not invariant. Dt matters most:
     a hoisted dt subtree would freeze the integrator step. *)
  Alcotest.(check bool) "Pop is variant" false (Licm.is_invariant tbls (Pop "I"));
  Alcotest.(check bool) "PopSum is variant" false (Licm.is_invariant tbls (PopSum ["S"; "I"]));
  Alcotest.(check bool) "Time is variant" false (Licm.is_invariant tbls Time);
  Alcotest.(check bool) "Dt is variant" false (Licm.is_invariant tbls Dt);
  Alcotest.(check bool) "TimeFunc (forcing) is variant" false (Licm.is_invariant tbls (TimeFunc "school"));
  Alcotest.(check bool) "BindingRef (state) is variant" false (Licm.is_invariant tbls (BindingRef "N"));
  (* exp(c) * dt is variant (contains Dt), so the whole product is never hoisted. *)
  Alcotest.(check bool) "exp(c)*dt is variant" false
    (Licm.is_invariant tbls (BinOp { op = Mul; left = UnOp { op = Exp; arg = Const 0.5 }; right = Dt }))

(* gh#284: `is_invariant` for a `TableLookup` must judge the table's cell bodies,
   not just its index. A state-referencing inline cell makes the whole lookup
   variant even with a constant index (else it would be hoisted and read stale).
   External tables (file-loaded numbers) and const-cell inline tables stay
   invariant; an unknown table is conservatively variant.

   This is a unit test on the predicate, not an end-to-end DSL→reject test:
   today's DSL cannot express a state-dependent inline table cell (the parser /
   dim-checker reject the precursors), so the `badtab` shape is built directly.
   The predicate is the forward-compatible guard for when such cells are
   allowed. *)
let test_licm_table_cell_invariance () =
  let open Ir in
  let const_tbls = tbls_of [inline_table "ct" [Const 1.0; Const 2.0]] in
  Alcotest.(check bool) "lookup into const-cell table is invariant" true
    (Licm.is_invariant const_tbls (TableLookup ("ct", [Const 0.0])));
  let state_cell_tbls = tbls_of [inline_table "badtab" [Pop "S"; Pop "I"]] in
  Alcotest.(check bool) "lookup into state-dependent inline table is variant" false
    (Licm.is_invariant state_cell_tbls (TableLookup ("badtab", [Const 0.0])));
  (* The whole enclosing expr inherits the variance — a `pow` over a bad cell is
     not hoistable, which is the soundness point. *)
  Alcotest.(check bool) "expr over a state-dependent cell is variant" false
    (Licm.is_invariant state_cell_tbls
       (BinOp { op = Pow; left = TableLookup ("badtab", [Const 0.0]); right = Const 2.0 }));
  let ext_tbls = tbls_of
    [{ name = "ext"; axes = []; kind = Ir.Real;
       values = External { ext_name = "ext.csv"; ext_cell = CellOne;
                           ext_default = None; ext_scale = 1.0;
                           ext_ignore = []; ext_declared_dims = [] };
       out_of_bounds = Error }] in
  Alcotest.(check bool) "lookup into external table is invariant" true
    (Licm.is_invariant ext_tbls (TableLookup ("ext", [Const 0.0])));
  Alcotest.(check bool) "lookup into unknown table is variant (conservative)" false
    (Licm.is_invariant (tbls_of []) (TableLookup ("nope", [Const 0.0])))

let test_licm_cost_threshold () =
  let open Ir in
  (* Worth hoisting iff a transcendental / Pow / Reduce is present. *)
  Alcotest.(check bool) "exp(x) is expensive" true
    (Licm.contains_expensive (UnOp { op = Exp; arg = Param "x" }));
  Alcotest.(check bool) "x^y is expensive" true
    (Licm.contains_expensive (BinOp { op = Pow; left = Param "x"; right = Const 2.0 }));
  Alcotest.(check bool) "Reduce is expensive" true
    (Licm.contains_expensive (Reduce [Param "a"; Param "b"]));
  Alcotest.(check bool) "R0*gamma is NOT worth hoisting" false
    (Licm.contains_expensive (BinOp { op = Mul; left = Param "R0"; right = Param "gamma" }));
  Alcotest.(check bool) "bare Param is NOT worth hoisting" false (Licm.contains_expensive (Param "x"))

let licm_kernel_src = {|
    time_unit = 'days
    dimensions { patch = [p0, p1] }
    compartments { S, E, I, R }
    stratify(by = patch)
    parameters {
      R0 : positive in [0.5, 6.0]
      gamma : rate in [0.05, 0.5]
      sigma : rate in [0.05, 0.5]
      gamma_k : positive in [0.5, 10.0]
    }
    tables {
      N0[patch] : count = [1000.0, 2000.0]
      dratio[src: patch, dst: patch] : positive = [[1.0, 2.0], [2.0, 1.0]]
    }
    let N[l in patch] = S[l] + E[l] + I[l] + R[l]
    transitions {
      infection[l in patch] : S[l] --> E[l]
        @ R0 * gamma * S[l]
          * sum(q in patch, N0[q] * exp(-1.0 * gamma_k * log(dratio[l, q])) * I[q] / N[q])
          / sum(r in patch, N0[r] * exp(-1.0 * gamma_k * log(dratio[l, r])))
      progression[l in patch] : E[l] --> I[l] @ sigma * E[l]
      recovery[l in patch] : I[l] --> R[l] @ gamma * I[l]
    }
    init { S_p0 = 990  I_p0 = 10 }
    simulate { from = 0 'days  to = 30 'days }
  |}

let rec count_per_eval_refs (e : Ir.expr) : int =
  let open Ir in
  match e with
  | PerEvalRef _ -> 1
  | BinOp { left; right; _ } -> count_per_eval_refs left + count_per_eval_refs right
  | UnOp { arg; _ } -> count_per_eval_refs arg
  | Cond { pred; then_; else_ } ->
    count_per_eval_refs pred + count_per_eval_refs then_ + count_per_eval_refs else_
  | TableLookup (_, idxs) | Reduce idxs -> List.fold_left (fun a e -> a + count_per_eval_refs e) 0 idxs
  | UncheckedDim u -> count_per_eval_refs u.inner
  | _ -> 0

let test_licm_hoists_kernel () =
  (* LICM is on by default, so the default compile hoists the kernel into
     per_eval_bindings; CAMDL_NO_LICM would force the inlined variant. The
     off-vs-on byte-identity is covered by the Rust A/B gate (gate_licm_ab.rs);
     here we check the pass fired and its output is well-formed.
     We do not re-apply Licm.licm_model to `m` — its input invariant is "no
     PerEvalRef present", which the hoisted `m` already violates. *)
  let m = match Compiler.compile ~name:"licm_kernel" licm_kernel_src with
    | Ok m -> m
    | Error e -> Alcotest.failf "compile failed: %s" e in
  (* The pass fired in the default pipeline: bindings were created and the rates
     reference them. *)
  Alcotest.(check bool) "default compile created per_eval bindings" true (m.per_eval_bindings <> []);
  let refs_in_rates =
    List.fold_left (fun acc (t : Ir.transition) -> acc + count_per_eval_refs t.rate) 0 m.transitions in
  Alcotest.(check bool) "rates reference PerEvalRefs" true (refs_in_rates > 0);
  (* Every hoisted body is invariant (no state/time/dt smuggled in), an
     invariant the Rust runtime relies on. *)
  let tbls = tbls_of m.tables in
  Alcotest.(check bool) "every per_eval body is invariant" true
    (List.for_all (fun (b : Ir.binding) -> Licm.is_invariant tbls b.bexpr) m.per_eval_bindings)

(* ── Binding param-free invariant (E512, defensive) ───────────────────────────
   The hoist/autodiff contract: [autodiff.ml] differentiates [BindingRef] to 0,
   so a hoisted [model.bindings] body must be param-free or its gradient is
   silently zeroed. [Validate.references_param] is
   the structural reachability check; the E512 error fires if any binding body
   reaches a Param. The expander's eligibility heuristic already excludes
   param-referencing lets, so on the clean corpus this does not fire — the test
   below asserts that the sparse-ring model (which does hoist `N[l]`) compiles
   without E512, which is non-vacuous because the model has bindings for the
   check to traverse. *)

(** Unit test of the reachability primitive on hand-built exprs. *)
let test_references_param_primitive () =
  let open Ir in
  (* No Param anywhere: state/time/const tree → false. *)
  let state_only =
    BinOp { op = Mul; left = Pop "S";
            right = Cond { pred = BinOp { op = Gt; left = Pop "N"; right = Const 0.0 };
                           then_ = BinOp { op = Div; left = Pop "I"; right = Pop "N" };
                           else_ = Const 0.0 } } in
  Alcotest.(check bool) "state/const tree has no Param" false
    (Validate.references_param state_only);
  (* A Param buried under a Reduce term → true. *)
  let with_param =
    Reduce [ Const 0.0;
             BinOp { op = Mul; left = Param "beta"; right = Pop "I" } ] in
  Alcotest.(check bool) "Param under Reduce is reached" true
    (Validate.references_param with_param);
  Alcotest.(check (option string)) "first_param names the offending param"
    (Some "beta") (Validate.first_param with_param);
  (* A BindingRef is a leaf — the check does not recurse into other bindings
     (each binding is validated in turn), so a bare BindingRef is param-free. *)
  Alcotest.(check bool) "BindingRef is a param-free leaf" false
    (Validate.references_param (BindingRef "N_p0"))

(** Clean-corpus assertion: the sparse-ring spatial model hoists `N[l]` into
    [model.bindings]; compiling it must not raise E512, and the model must
    actually carry bindings (else the invariant runs over nothing). *)
let test_binding_invariant_clean_on_spatial () =
  let m = match Compiler.compile ~name:"sparse_ring" sparse_ring_src with
    | Ok m -> m
    | Error e -> Alcotest.failf "spatial model should compile, got: %s" e
  in
  (* Non-vacuity: there are hoisted bindings for the invariant to traverse. *)
  Alcotest.(check bool) "spatial model has hoisted bindings"
    true (m.bindings <> []);
  (* And every binding body is param-free (the contract holds on the corpus). *)
  List.iter (fun (b : Ir.binding) ->
    Alcotest.(check bool)
      (Printf.sprintf "binding '%s' is param-free" b.bname)
      false (Validate.references_param b.bexpr)
  ) m.bindings

(** Negative control: the invariant is live, not dead code. Take a real model,
    inject a Param into one binding body (the failure the front-end heuristic is
    supposed to prevent), and confirm [Validate.validate] reports it. This is
    the red the DSL itself cannot easily produce, exercised at the IR level. *)
let test_binding_invariant_catches_poisoned_binding () =
  let m = match Compiler.compile ~name:"sparse_ring" sparse_ring_src with
    | Ok m -> m
    | Error e -> Alcotest.failf "spatial model should compile, got: %s" e
  in
  let b0 = match m.bindings with
    | b :: _ -> b
    | [] -> Alcotest.fail "expected at least one hoisted binding"
  in
  (* Splice a param into the first binding's body: N[l] -> N[l] + beta. *)
  let poisoned =
    { b0 with Ir.bexpr =
        Ir.BinOp { op = Ir.Add; left = b0.Ir.bexpr; right = Ir.Param "beta" } } in
  let m' = { m with Ir.bindings = poisoned :: List.tl m.bindings } in
  match Validate.validate m' with
  | Ok () -> Alcotest.fail "expected ParamInBinding error, got Ok"
  | Error errs ->
    let fired = List.exists (function
      | Validate.ParamInBinding (b, p) -> b = b0.Ir.bname && p = "beta"
      | _ -> false) errs in
    Alcotest.(check bool) "ParamInBinding fired for the poisoned binding"
      true fired

(** A typed `let` with a constant body is a model constant, not a parameter
    It compiles to an entry of
    [model.constants] carrying its value and kind, it is absent from
    [model.parameters], and every use reads it through [ConstRef] — so a `let`
    over it (`w = 2 * omega`, `w2 = w`) is param-free and the E512 invariant
    holds with it hoisted. No rate reaches a [Param] through it. *)
let test_typed_const_let_is_a_constant_not_a_parameter () =
  let m = compile_expect_ok {|
time_unit = 'days
compartments { S, I, R }
let N = S + I + R
parameters { beta : rate in [0.001, 2.0]  gamma : rate in [0.001, 1.0] }
let omega : rate = 0.01
let w = 2 * omega
let w2 = w
transitions {
  infection : S --> I @ beta * S * (I / N)
  recovery  : I --> R @ gamma * I
  waning    : R --> S @ w * R
  waning2   : R --> S @ w2 * R
  waning3   : R --> S @ omega * R
}
init { S = 990  I = 10 }
simulate { from = 0 'days to = 10 'days }
|} in
  Alcotest.(check bool) "omega is not an IR parameter" false
    (List.exists (fun (p : Ir.parameter) -> p.Ir.name = "omega") m.Ir.parameters);
  (match m.Ir.constants with
   | [ c ] ->
     Alcotest.(check string) "constant name" "omega" c.Ir.c_name;
     Alcotest.(check (float 0.0)) "constant value" 0.01 c.Ir.c_value;
     Alcotest.(check string) "constant kind" "rate" (Ir.param_kind_name c.Ir.c_kind)
   | cs -> Alcotest.failf "expected one constant, got %d" (List.length cs));
  List.iter (fun (b : Ir.binding) ->
    Alcotest.(check bool)
      (Printf.sprintf "binding '%s' is param-free" b.Ir.bname)
      false (Validate.references_param b.Ir.bexpr)) m.Ir.bindings;
  let rec mentions_const = function
    | Ir.ConstRef "omega" -> true
    | Ir.BinOp b -> mentions_const b.left || mentions_const b.right
    | Ir.UnOp u -> mentions_const u.arg
    | _ -> false
  in
  let rate n = match List.find_opt (fun (t : Ir.transition) -> t.Ir.name = n)
                       m.Ir.transitions with
    | Some t -> t.Ir.rate | None -> Alcotest.failf "transition %s missing" n in
  Alcotest.(check (option string)) "waning3 reaches no parameter" None
    (Validate.first_param (rate "waning3"));
  Alcotest.(check bool) "waning3 reads the constant through ConstRef" true
    (mentions_const (rate "waning3"));
  (* `w = 2 * omega` is param-free, so it is hoisted, and its body is the
     constant reference. *)
  (match List.find_opt (fun (b : Ir.binding) -> b.Ir.bname = "w") m.Ir.bindings with
   | Some b -> Alcotest.(check bool) "w's body reads ConstRef omega" true (mentions_const b.Ir.bexpr)
   | None -> Alcotest.fail "w was not hoisted")

(* ── Cost report (--cost-report) ──────────────────────────────────────────────
   The cost report is read-only over the (unfolded) expanded model plus a local
   Constant_fold pass. On the sparse-ring model the report must show the
   sparse-coupling fold collapsing the FOI Reduce (after < before), the hoisted
   N[l] bindings carrying their expected reference counts, and the duplicated
   guarded-FOI subexprs surfacing. The renderer is also smoke-run to a buffer to
   confirm it produces output without raising. *)

(** Compile the sparse-ring fixture unfolded (mirrors inspect's front-end-only
    path), so the report's local fold has something to collapse. *)
let sparse_ring_unfolded () =
  with_fold_disabled (fun () ->
    match Compiler.compile ~name:"sparse_ring" sparse_ring_src with
    | Ok m -> m
    | Error e -> Alcotest.failf "compile failed: %s" e)

let test_cost_report_numbers_sane () =
  let m = sparse_ring_unfolded () in
  let rates = List.map (fun (t : Ir.transition) -> t.rate) m.transitions in
  (* Reduce terms: the fold strictly collapses the sparse coupling sum. *)
  let reduce_before =
    List.fold_left (fun a e -> a + Inspect.reduce_term_count e) 0 rates in
  let folded = Constant_fold.fold_model m in
  let folded_rates = List.map (fun (t : Ir.transition) -> t.rate) folded.transitions in
  let reduce_after =
    List.fold_left (fun a e -> a + Inspect.reduce_term_count e) 0 folded_rates in
  Alcotest.(check bool) "fold strictly shrinks Reduce terms"
    true (reduce_after < reduce_before);
  (* 4 patches × P=4-term FOI Reduce = 16 terms before; k=2 sparse ring → 8. *)
  Alcotest.(check int) "Reduce terms before fold" 16 reduce_before;
  Alcotest.(check int) "Reduce terms after fold" 8 reduce_after;
  (* The hoisted N[l] bindings exist and are referenced from the rates. The
     ring couples each patch to 2 neighbours, and N[l] appears both in the
     direct I[l]/N[l] term and in every neighbour's coupling term, so each
     binding is referenced more than once (the reuse the report highlights). *)
  let n_binding = List.find_opt (fun (b : Ir.binding) -> b.bname = "N_p0") m.bindings in
  (match n_binding with
   | None -> Alcotest.fail "expected hoisted binding N_p0"
   | Some b ->
     let refs = List.fold_left (fun a e -> a + Inspect.count_bindingref b.bname e) 0 rates in
     Alcotest.(check bool) "N_p0 is referenced more than once (reuse)" true (refs > 1));
  (* Duplicated guarded-FOI subexprs surface (the repeated
     `if N[q] > 0 then I[q]/N[q] else 0` guards appear ≥3 times). *)
  let all_exprs = rates @ List.map (fun (b : Ir.binding) -> b.bexpr) m.bindings in
  let dups = Inspect.count_duplicated_subexprs all_exprs in
  Alcotest.(check bool) "duplicated subexprs detected" true (dups > 0)

let test_cost_report_renders_without_raising () =
  let m = sparse_ring_unfolded () in
  (* Smoke: render to a buffer. run_cost_report ignores its ctx argument, so
     any ctx will do; a detail compile supplies one. *)
  let buf = Buffer.create 512 in
  let ppf = Format.formatter_of_buffer buf in
  let detail =
    match Compiler.compile_detail_result ~name:"sparse_ring" sparse_ring_src with
    | Ok d -> d
    | Error e -> Alcotest.failf "detail compile failed: %s" e
  in
  Inspect.run_cost_report ppf m detail.ctx;
  Format.pp_print_flush ppf ();
  let out = Buffer.contents buf in
  (* Substring search without pulling in Str. *)
  let contains hay needle =
    let nlen = String.length needle and hlen = String.length hay in
    let rec at i =
      if i + nlen > hlen then false
      else if String.sub hay i nlen = needle then true
      else at (i + 1)
    in nlen = 0 || at 0
  in
  Alcotest.(check bool) "report mentions 'cost report'" true (contains out "cost report");
  Alcotest.(check bool) "report mentions Reduce terms" true (contains out "Reduce terms")

(** Hazard-idiom detector is live: `1 - exp(x)` is recognized. *)
let test_cost_report_hazard_idiom_detected () =
  let m = match Compiler.compile ~name:"hazard" {|
    time_unit = 'days
    compartments { S, I }
    parameters { gamma : rate }
    transitions {
      recovery : I --> S  @ I * (1 - exp(-gamma * dt)) / dt
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 30 'days }
  |} with
    | Ok m -> m
    | Error e -> Alcotest.failf "hazard model compile failed: %s" e
  in
  let rates = List.map (fun (t : Ir.transition) -> t.rate) m.transitions in
  let hz = List.fold_left (fun a e -> a + Inspect.count_hazard_idioms e) 0 rates in
  Alcotest.(check int) "one 1 - exp(x) hazard form detected" 1 hz

(* min/max wire through the DSL surface to the already-supported Ir.BinOp
   Min/Max (the IR, Rust eval, dimcheck, and autodiff already handle them). *)
let test_min_max_wire_to_binop () =
  let m = match Compiler.compile ~name:"minmax" {|
    time_unit = 'days
    compartments { S, I }
    parameters {
      beta  : rate
      gamma : rate
    }
    transitions {
      infect  : S --> I @ min(beta, gamma) * I
      recover : I --> S @ max(beta, gamma) * I
    }
    init { S = 1  I = 0 }
    simulate { from = 0 'days  to = 1 'days }
  |} with
    | Ok m    -> m
    | Error e -> Alcotest.failf "min/max compile failed: %s" e
  in
  let has_op op (t : Ir.transition) =
    let rec go = function
      | Ir.BinOp b   -> b.op = op || go b.left || go b.right
      | Ir.UnOp u    -> go u.arg
      | Ir.Cond c    -> go c.pred || go c.then_ || go c.else_
      | Ir.Reduce ts -> List.exists go ts
      | _            -> false
    in go (tr_rate t)
  in
  Alcotest.(check bool) "infect rate contains BinOp Min" true
    (has_op Ir.Min (find_transition m "infect"));
  Alcotest.(check bool) "recover rate contains BinOp Max" true
    (has_op Ir.Max (find_transition m "recover"))

(* ── Comparison operators ───────────────────────────────────────────────────
   Compile a model that uses a comparison in a rate: `if S > 0 then ... else 0`.
   The compiled rate should contain a Cond node wrapping a BinOp(Gt,...). ── *)

let test_comparison_in_rate () =
  let src = {|
    compartments { S, I, R }
    parameters {
      beta  : rate
      gamma : rate
      N0    : count
      I0    : count
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ if S > 0 then beta * S * I / N else 0.0
      recovery  : I --> R  @ gamma * I
    }
    init {
      S = N0 - I0
      I = I0
    }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  match Compiler.compile ~name:"test_cmp" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let infection = find_transition m "infection" in
    let rate = tr_rate infection in
    let rec contains_gt = function
      | Ir.Cond { pred; _ } -> contains_gt pred
      | Ir.BinOp { op = Ir.Gt; _ } -> true
      | Ir.BinOp b -> contains_gt b.left || contains_gt b.right
      | Ir.UnOp u -> contains_gt u.arg
      | _ -> false
    in
    Alcotest.(check bool) "rate contains Gt comparison" true (contains_gt rate)

(* ── Output schedule step ───────────────────────────────────────────────────
   With an empty trajectories block, or no output block, the output schedule is
   OutRegular with the default step 1.0; the horizon (gh#143) lives in
   simulation.t_end, taken from simulate's `to`. An explicit `every` and `at`
   are tested further down. ───────────────────────────────────────────────── *)

let test_output_format_from_decl () =
  let src = {|
    compartments { S, I, R }
    parameters {
      beta  : rate
      gamma : rate
      N0    : count
      I0    : count
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init {
      S = N0 - I0
      I = I0
    }
    simulate { from = 0 'days  to = 120 'days }
    output { trajectories { } }
  |} in
  match Compiler.compile ~name:"test_output_fmt" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (* output block present → step defaults to 1.0 *)
    (match m.Ir.output.Ir.times with
     | Ir.OutRegular r ->
       Alcotest.(check (float 0.01)) "default step" 1.0 r.Ir.step
     | _ -> Alcotest.fail "expected OutRegular schedule");
    (* gh#143: the output schedule carries no end of its own; the runtime
       derives output times up to `simulation.t_end`. *)
    Alcotest.(check (float 0.01)) "t_end" 120.0 m.Ir.simulation.Ir.t_end

let test_output_step_default () =
  let src = {|
    compartments { S, I, R }
    parameters {
      beta  : rate
      gamma : rate
      N0    : count
      I0    : count
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init {
      S = N0 - I0
      I = I0
    }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  match Compiler.compile ~name:"test_output_default" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (match m.Ir.output.Ir.times with
     | Ir.OutRegular r ->
       Alcotest.(check (float 0.01)) "default output step" 1.0 r.Ir.step
     | _ -> Alcotest.fail "expected OutRegular schedule")

(* Regression: the default output schedule must cover exactly the requested
   window [t_start, t_end]. With anchored models that resolve `from =
   date(...)` to a negative t_start, a `start = 0.0` would leave [t_start, 0)
   without snapshots and the `--obs-only` writer (and any state-at-obs-time
   consumer) would hard-exit with "no snapshot at or before t=…" for pre-origin
   observations. The default is `start = t_start`. *)

let test_output_default_start_unanchored_stays_zero () =
  (* Unanchored (no origin), from = 0 → t_start = 0 → output.start = 0.0
     (the common case; start = t_start is trivially 0 here). *)
  let src = {|
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  match Compiler.compile ~name:"test_output_unanchored_start" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (match m.Ir.output.Ir.times with
     | Ir.OutRegular r ->
       Alcotest.(check (float 1e-9)) "output.start stays 0.0" 0.0 r.Ir.start
     | _ -> Alcotest.fail "expected OutRegular schedule")

let test_output_default_start_anchored_negative_t_start () =
  (* Anchored with `from = date("2020-01-21")` before `origin =
     date("2020-02-24")` → t_start = -34. The default output schedule
     must start at -34, not 0, so snapshots cover the full integration
     window. *)
  let src = {|
    time_unit = 'days
    origin = date("2020-02-24")
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = date("2020-01-21")  to = date("2020-06-22") }
  |} in
  match Compiler.compile ~name:"test_output_anchored_neg_start" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    Alcotest.(check (float 1e-9)) "t_start" (-34.0) m.Ir.simulation.Ir.t_start;
    (match m.Ir.output.Ir.times with
     | Ir.OutRegular r ->
       Alcotest.(check (float 1e-9))
         "output.start covers negative t_start" (-34.0) r.Ir.start
     | _ -> Alcotest.fail "expected OutRegular schedule")

let test_output_default_start_anchored_positive_t_start () =
  (* Anchored with `from = date("2020-07-01")` *after* `origin =
     date("2020-01-01")` → t_start = 182. The default output schedule must
     start at t_start (182), not 0: otherwise the trajectory is emitted over
     [0, t_end] instead of the requested [from, to], producing rows at times
     the dynamics never visited (and, alongside the t_start prologue snapshot,
     non-monotonic time). This is the anchored-positive counterpart of the
     negative-t_start case above. *)
  let src = {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = date("2020-07-01")  to = date("2020-07-12") }
  |} in
  match Compiler.compile ~name:"test_output_anchored_pos_start" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    Alcotest.(check (float 1e-9)) "t_start" 182.0 m.Ir.simulation.Ir.t_start;
    (match m.Ir.output.Ir.times with
     | Ir.OutRegular r ->
       Alcotest.(check (float 1e-9))
         "output.start = t_start (window is [from, to], not [0, to])"
         182.0 r.Ir.start
     | _ -> Alcotest.fail "expected OutRegular schedule")

(* Output trajectory customization: the trajectories block accepts
   `every = E` (regular cadence) and `at = [...]` (explicit times), mirroring
   the observation schedule surface, plus `format = NAME`. *)

let output_model_body = {|
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |}

let test_output_every_explicit () =
  let src = output_model_body ^ "output { trajectories { every = 7 'days } }" in
  match Compiler.compile ~name:"test_output_every" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (match m.Ir.output.Ir.times with
     | Ir.OutRegular r ->
       Alcotest.(check (float 0.01)) "explicit step from every=7" 7.0 r.Ir.step
     | _ -> Alcotest.fail "expected OutRegular schedule")

let test_output_every_subunit () =
  (* the user-facing goal: finer-scale trajectories via sub-unit cadence *)
  let src = output_model_body ^ "output { trajectories { every = 0.5 'days } }" in
  match Compiler.compile ~name:"test_output_subunit" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (match m.Ir.output.Ir.times with
     | Ir.OutRegular r ->
       Alcotest.(check (float 0.001)) "sub-unit step from every=0.5" 0.5 r.Ir.step
     | _ -> Alcotest.fail "expected OutRegular schedule")

let test_output_at_times () =
  let src = output_model_body ^ "output { trajectories { at = [10, 20, 30] } }" in
  match Compiler.compile ~name:"test_output_at" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (match m.Ir.output.Ir.times with
     | Ir.OutAtTimes ts ->
       Alcotest.(check (list (float 0.01))) "explicit times" [10.0; 20.0; 30.0] ts
     | _ -> Alcotest.fail "expected OutAtTimes schedule")

let test_output_format_parquet () =
  let src = output_model_body
            ^ "output { trajectories { every = 1 'days format = parquet } }" in
  (* The declared format is kept in the declared model; the compiled model
     has no format field. *)
  match Compiler.compile_with_declared ~name:"test_output_fmt_parquet" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok (_, _, d) ->
    (match d.Declared.dm_output with
     | Some { Declared.ou_trajectories = Some t; _ } ->
       Alcotest.(check string) "format parquet" "parquet" t.Declared.to_format
     | _ -> Alcotest.fail "expected a declared trajectories entry")

let test_output_every_and_at_conflict () =
  (* specifying both schedules is ambiguous -> hard error, not silent pick *)
  let src = output_model_body
            ^ "output { trajectories { every = 1 'days at = [5] } }" in
  match Compiler.compile ~name:"test_output_conflict" src with
  | Error _ -> ()  (* expected: conflicting schedule rejected *)
  | Ok _ -> Alcotest.fail "expected error: every and at are mutually exclusive"

(* Observations and output share the `schedule_core` grammar/AST, and their
   expander lowerings agree: both lower `every` to start = t_start. For
   t_start > 0 (here from = 10 'days) obs.start and output.start both equal
   10, so the trajectory covers [from, to] and the observation times (which
   PGAS conditions on) line up with it. A lowering that starts either schedule
   at min(0, t_start) fails here. *)
let test_obs_output_start_agrees () =
  let src = {|
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  rho : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 10 'days  to = 120 'days }
    observations {
      cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 1 'days)
        projected     = incidence(recovery)
        emit_schedule = every 1 'days
        cases         ~ poisson(rate = rho * projected)
      }
    }
    output { trajectories { every = 1 'days } }
  |} in
  match Compiler.compile ~name:"test_obs_out_start" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (match m.Ir.output.Ir.times with
     | Ir.OutRegular r ->
       Alcotest.(check (float 1e-9)) "output.start = t_start = 10" 10.0 r.Ir.start
     | _ -> Alcotest.fail "expected OutRegular output schedule");
    (match m.Ir.observations with
     | om :: _ ->
       (match om.Ir.emit_schedule with
        | Some (Ir.ObsRegular r) ->
          Alcotest.(check (float 1e-9))
            "obs.start = t_start = 10 (agrees with output.start)" 10.0 r.Ir.start
        | _ -> Alcotest.fail "expected ObsRegular emit_schedule")
     | [] -> Alcotest.fail "expected an observation model")

(* ── §4.2 — stratified observation header emits a `stratum` selector ──────────
   A `cases[p in patch]` observation expands to one IR leaf per patch level
   (`cases_urban`, `cases_rural`). Each leaf must carry a structured
   `stratum = [("patch", <level>)]` selector (the by-name routing key the Rust
   long-form loader uses), and it must round-trip through serde. ───────────── *)
let test_stratified_observation_emits_stratum () =
  let src = {|
    time_unit = 'days
    dimensions { patch = [urban, rural] }
    compartments { S, I, R }
    stratify(by = patch)
    parameters { beta : rate  gamma : rate  rho : probability }
    let N[p in patch] = S[p] + I[p] + R[p]
    transitions {
      infection[p in patch] : S[p] --> I[p]  @ beta * S[p] * I[p] / N[p]
      recovery[p in patch]  : I[p] --> R[p]  @ gamma * I[p]
    }
    init { S[urban] = 990  I[urban] = 10  S[rural] = 999  I[rural] = 1 }
    simulate { from = 0 'days  to = 100 'days }
    observations {
      cases[p in patch] {
        columns       { time : time, patch : dim, cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection[p])
        emit_schedule = every 7 'days
        cases         ~ poisson(rate = rho * projected)
      }
    }
  |} in
  let m = compile_expect_ok src in
  let find name =
    List.find (fun (o : Ir.observation_model) -> o.Ir.name = name) m.Ir.observations in
  let check_leaf name level =
    let o = find name in
    Alcotest.(check (list (pair string string)))
      (Printf.sprintf "%s stratum = [(patch, %s)]" name level)
      [("patch", level)] o.Ir.stratum
  in
  check_leaf "cases_urban" "urban";
  check_leaf "cases_rural" "rural";
  (* Round-trip through serde: the `stratum` field survives serialise +
     deserialise (and is omitted when empty — an unstratified golden is
     byte-identical, asserted by the golden gate). *)
  let json = Serde.model_to_string m in
  let m2 = match Serde.model_of_string json with
    | Ok m -> m
    | Error e -> Alcotest.failf "round-trip parse failed: %s" e in
  let o2 = List.find
    (fun (o : Ir.observation_model) -> o.Ir.name = "cases_urban") m2.Ir.observations in
  Alcotest.(check (list (pair string string)))
    "round-tripped stratum" [("patch", "urban")] o2.Ir.stratum

(* ── Parameterised table values ──────────────────────────────────────────────
   Compile a model with a table that references a parameter. The compiled
   table values should include Ir.Param "beta_mf", not drop it. ─────────── *)

let test_parameterised_table () =
  let src = {|
    dimensions { sex = [m, f] }
    compartments { S, I, R }
    stratify(by = sex)
    parameters {
      beta_mf : rate
      beta_fm : rate
      gamma   : rate
      N0      : count
      I0      : count
    }
    tables {
      B_sex[a: sex, b: sex] : rate 'per_day = [[0.0, beta_mf], [beta_fm, 0.0]]
    }
    let N = S_m + I_m + R_m + S_f + I_f + R_f
    transitions {
      infection[a in sex] : S[a] --> I[a]
        @ sum(b in sex, B_sex[a, b] * I[b]) / N
      recovery[a in sex]  : I[a] --> R[a]  @ gamma * I[a]
    }
    init {
      S_m = N0 - I0
      I_m = I0
      S_f = N0
    }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  match Compiler.compile ~name:"test_param_table" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (match List.find_opt (fun (t : Ir.table) -> t.Ir.name = "B_sex") m.Ir.tables with
     | None -> Alcotest.fail "B_sex table not found"
     | Some tbl ->
       (* The 2nd entry (index 1) should be Ir.Param "beta_mf" *)
       let values = match tbl.Ir.values with
         | Ir.Scalars vs -> vs
         | Ir.Lists _ -> Alcotest.fail "expected Scalars table, got Lists"
         | Ir.External _ -> Alcotest.fail "expected Scalars table, got External"
       in
       let second = List.nth values 1 in
       (match second with
        | Ir.Param "beta_mf" ->
          ()  (* pass *)
        | other ->
          Alcotest.failf "expected Ir.Param \"beta_mf\", got: %s"
            (Serde.model_to_string
               { m with Ir.tables = [{tbl with Ir.values = Ir.Scalars [other]}] })))

(* ── Old `×` / `*` table-dimension syntax now emits E128 ─────────────────────
   The old `name : d × d = …` / `name : d * d = …` declaration syntax was
   replaced by `name[a: d, b: d] : kind = …`. Both separators must produce
   E128 suggesting the bracketed form. *)
let dim_sep_table_src sep = Printf.sprintf {|
    dimensions { sex = [m, f] }
    compartments { S, I, R }
    stratify(by = sex)
    parameters {
      beta_mf : rate
      beta_fm : rate
      gamma   : rate
      N0      : count
      I0      : count
    }
    tables {
      B_sex : sex %s sex = [[0.0, beta_mf], [beta_fm, 0.0]]
    }
    let N = S_m + I_m + R_m + S_f + I_f + R_f
    transitions {
      infection[a in sex] : S[a] --> I[a]
        @ sum(b in sex, B_sex[a, b] * I[b]) / N
      recovery[a in sex]  : I[a] --> R[a]  @ gamma * I[a]
    }
    init {
      S_m = N0 - I0
      I_m = I0
      S_f = N0
    }
    simulate { from = 0 'days  to = 120 'days }
  |} sep

let test_dim_sep_asterisk_equals_cross () =
  compile_expect_error_code ~code:"E128" ~contains:"B_sex[a: sex, b: sex]"
    (dim_sep_table_src "×");
  compile_expect_error_code ~code:"E128" ~contains:"B_sex[a: sex, b: sex]"
    (dim_sep_table_src "*")

(* ── Unicode `→` as an alias for `-->` in transitions ─────────────────────────
   The flow arrow accepts both the canonical ASCII `-->` and the Unicode `→`
   (U+2192), so a transition pasted from prose or typed under `->` autocorrect
   compiles as written. The arrow is purely syntactic — it separates sources
   from destinations — so the two spellings must yield byte-identical IR. *)
let flow_arrow_src arrow = Printf.sprintf {|
    compartments { S, I, R }
    parameters {
      beta  : rate
      gamma : rate
      N0    : count
      I0    : count
    }
    let N = S + I + R
    transitions {
      infection : S %s I @ beta * S * I / N
      recovery  : I %s R @ gamma * I
    }
    init {
      S = N0 - I0
      I = I0
    }
    simulate { from = 0 'days  to = 120 'days }
  |} arrow arrow

let test_flow_arrow_unicode_equals_ascii () =
  let s_ascii   = Serde.model_to_string (compile_expect_ok (flow_arrow_src "-->")) in
  let s_unicode = Serde.model_to_string (compile_expect_ok (flow_arrow_src "→")) in
  if not (String.equal s_ascii s_unicode) then
    Alcotest.failf
      "IR differs between `-->` and `→` flow arrows:\n--> =\n%s\n\n→ =\n%s"
      s_ascii s_unicode

(* ── Table unit conversion (spec §6.1) ───────────────────────────────────────
   `tables { x : dim 'unit = [...] }` annotations must scale inline values
   from the declared unit to the model's `time_unit`. The regression: the unit
   was parsed (TDimUnit) but dropped in the expander, so
   `age_dur : group 'years = [5, 60]` with `time_unit = 'days` compiled to
   verbatim [5, 60] instead of 365.2425 times each value. See incident
   `docs/dev/incidents/2026-04-21-table-unit-annotations-ignored.md`. *)

let assert_inline_const ~epsilon tbl idx expected =
  let values = match tbl.Ir.values with
    | Ir.Scalars vs -> vs
    | Ir.Lists _ -> Alcotest.fail "expected Scalars, got Lists"
    | Ir.External _ -> Alcotest.fail "expected Scalars, got External"
  in
  match List.nth values idx with
  | Ir.Const f when Float.abs (f -. expected) < epsilon -> ()
  | Ir.Const f ->
    Alcotest.failf "entry %d: expected %f (±%f), got %f" idx expected epsilon f
  | _ -> Alcotest.failf "entry %d: expected Ir.Const, got non-const" idx

let test_table_years_annotation_scales_to_days () =
  (* With time_unit = 'days, `[5, 60] 'years` must materialise as days. *)
  let src = {|
    time_unit = 'days
    dimensions { group = [young, old] }
    compartments { S, I }
    stratify(by = group)
    parameters { beta : rate }
    tables { age_dur[group] : duration 'years = [5, 60] }
    let N = S_young + I_young + S_old + I_old
    transitions {
      recovery[g in group] : I[g] --> S[g]
        @ (1.0 / age_dur[g]) * I[g]
    }
    init { S_young = 500 I_young = 10 S_old = 500 I_old = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m = compile_expect_ok src in
  let tbl = List.find (fun (t : Ir.table) -> t.Ir.name = "age_dur") m.Ir.tables in
  (* days_per Years = 365.2425 (Gregorian, not Julian 365.25) *)
  assert_inline_const ~epsilon:1e-6 tbl 0 (5.0 *. 365.2425);
  assert_inline_const ~epsilon:1e-6 tbl 1 (60.0 *. 365.2425)

let test_table_per_day_annotation_with_weeks_unit () =
  (* With time_unit = 'weeks, `[0.1] 'per_day` means 0.1 /day = 0.7 /week. *)
  let src = {|
    time_unit = 'weeks
    dimensions { group = [adult] }
    compartments { S, I }
    stratify(by = group)
    parameters { beta : rate }
    tables { mort[group] : rate 'per_day = [0.1] }
    let N = S_adult + I_adult
    transitions {
      death[g in group] : I[g] -->   @ mort[g] * I[g]
    }
    init { S_adult = 90 I_adult = 10 }
    simulate { from = 0 'weeks  to = 10 'weeks }
  |} in
  let m = compile_expect_ok src in
  let tbl = List.find (fun (t : Ir.table) -> t.Ir.name = "mort") m.Ir.tables in
  assert_inline_const ~epsilon:1e-6 tbl 0 0.7

let test_table_read_path_scales_unit () =
  (* The `read("file.tsv")` loader had the same bug as the inline path: a
     unit-annotated table loaded from a TSV file must have its values
     scaled. *)
  let tmp = Filename.temp_file "camdl_read_unit" ".tsv" in
  (* TSV: one row per stratum, columns are `group` + `age_dur`. *)
  let oc = open_out tmp in
  output_string oc "group\tage_dur\n";
  output_string oc "a\t5\n";
  output_string oc "b\t60\n";
  close_out oc;
  let src = Printf.sprintf {|
    time_unit = 'days
    dimensions { group = [a, b] }
    compartments { S, I }
    stratify(by = group)
    parameters { beta : rate }
    tables { age_dur[group] : duration 'years = read("%s") }
    let N = S_a + I_a + S_b + I_b
    transitions {
      recovery[g in group] : I[g] --> S[g]  @ (1.0 / age_dur[g]) * I[g]
    }
    init { S_a = 500 I_a = 10 S_b = 500 I_b = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} tmp in
  let m = compile_expect_ok src in
  let tbl = List.find (fun (t : Ir.table) -> t.Ir.name = "age_dur") m.Ir.tables in
  assert_inline_const ~epsilon:1e-6 tbl 0 (5.0 *. 365.2425);
  assert_inline_const ~epsilon:1e-6 tbl 1 (60.0 *. 365.2425);
  Sys.remove tmp

(* ── `camdlc --emit-deps`: the compile read-closure ──────────────────────────
   [compile_with_reads] returns the distinct external data files the compile
   opened (as-written, resolved), powering the MRE-bundle depfile. *)

let test_emit_deps_records_read_closure () =
  let tmp = Filename.temp_file "camdl_emit_deps" ".tsv" in
  let oc = open_out tmp in
  output_string oc "group\tage_dur\n";
  output_string oc "a\t5\n";
  output_string oc "b\t60\n";
  close_out oc;
  let src = Printf.sprintf {|
    time_unit = 'days
    dimensions { group = [a, b] }
    compartments { S, I }
    stratify(by = group)
    parameters { beta : rate }
    tables { age_dur[group] : duration 'years = read("%s") }
    let N = S_a + I_a + S_b + I_b
    transitions {
      recovery[g in group] : I[g] --> S[g]  @ (1.0 / age_dur[g]) * I[g]
    }
    init { S_a = 500 I_a = 10 S_b = 500 I_b = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} tmp in
  (match Compiler.compile_with_reads ~name:"test" src with
   | Ok (_m, reads) ->
     Alcotest.(check int) "one distinct read file" 1 (List.length reads);
     let (_as_written, resolved) = List.hd reads in
     (* An absolute temp path passes through [resolve_data_path] unchanged. *)
     Alcotest.(check string) "resolved path is the read file" tmp resolved
   | Error e -> Alcotest.failf "compile_with_reads failed: %s" e);
  Sys.remove tmp

(* Negative control: a model with no read() has an empty read-closure — so the
   "one read" assertion above is testing the recording, not a constant. *)
let test_emit_deps_empty_when_no_reads () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    let N = S + I + R
    parameters { beta : rate  gamma : rate }
    transitions {
      infection : S --> I  @ beta * S * (I / N)
      recovery  : I --> R  @ gamma * I
    }
    init { S = 990 I = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  match Compiler.compile_with_reads ~name:"test" src with
  | Ok (_m, reads) ->
    Alcotest.(check int) "no read() → empty closure" 0 (List.length reads)
  | Error e -> Alcotest.failf "compile_with_reads failed: %s" e

(* ── gh#144 — read() data-file header robustness ─────────────────────────────
   read_csv_rows read the first physical line as the header unconditionally,
   even when that line was a `#` provenance comment. A 1-column tab-free
   comment then mis-mapped as a 0/1-column "header" against a multi-dim table,
   tripping `List.combine dim_names header_dims` with an uncaught
   Invalid_argument crash instead of skipping the comment (a) or diagnosing a
   genuinely malformed header (b). ────────────────────────────────────────── *)

(* (a) A leading `#` provenance comment block is skipped; the first non-comment
   line is the header, and the table loads identically to the comment-free
   case. *)
let test_table_read_skips_leading_comment () =
  let tmp = Filename.temp_file "camdl_read_comment" ".tsv" in
  let oc = open_out tmp in
  (* Two leading comment lines (source URL + fetch date), then the header.
     The comments are tab-free single columns; the table has two dims. *)
  output_string oc "# source: https://example.org/contact_matrix\n";
  output_string oc "# fetched: 2026-05-31\n";
  output_string oc "row\tcol\tC\n";
  output_string oc "a\ta\t1.0\n";
  output_string oc "a\tb\t0.5\n";
  output_string oc "b\ta\t0.5\n";
  output_string oc "b\tb\t1.0\n";
  close_out oc;
  let src = Printf.sprintf {|
    time_unit = 'days
    dimensions { row = [a, b]  col = [a, b] }
    compartments { S }
    stratify(by = row)
    stratify(by = col)
    parameters { beta : rate }
    tables { C[row, col] : positive = read("%s") }
    let N = S_a_a + S_a_b + S_b_a + S_b_b
    transitions {
      dummy[r in row, c in col] : S[r, c] -->   @ beta * C[r, c] * S[r, c]
    }
    init { S_a_a = 1 S_a_b = 1 S_b_a = 1 S_b_b = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} tmp in
  let m = compile_expect_ok src in
  let tbl = List.find (fun (t : Ir.table) -> t.Ir.name = "C") m.Ir.tables in
  (* Row-major 2×2: [a,a]=1.0 [a,b]=0.5 [b,a]=0.5 [b,b]=1.0 *)
  assert_inline_const ~epsilon:1e-12 tbl 0 1.0;
  assert_inline_const ~epsilon:1e-12 tbl 1 0.5;
  assert_inline_const ~epsilon:1e-12 tbl 2 0.5;
  assert_inline_const ~epsilon:1e-12 tbl 3 1.0;
  Sys.remove tmp

(* (b) A genuinely malformed header (missing axis/value columns) diagnoses
   cleanly with E383 instead of crashing the compiler. *)
let test_table_read_malformed_header_e221 () =
  let tmp = Filename.temp_file "camdl_read_badhdr" ".tsv" in
  let oc = open_out tmp in
  (* Header has one column but the table is 2-D (row, col) + value column C. *)
  output_string oc "row\n";
  output_string oc "a\ta\t1.0\n";
  close_out oc;
  let src = Printf.sprintf {|
    time_unit = 'days
    dimensions { row = [a, b]  col = [a, b] }
    compartments { S }
    stratify(by = row)
    stratify(by = col)
    parameters { beta : rate }
    tables { C[row, col] : positive = read("%s") }
    let N = S_a_a + S_a_b + S_b_a + S_b_b
    transitions {
      dummy[r in row, c in col] : S[r, c] -->   @ beta * C[r, c] * S[r, c]
    }
    init { S_a_a = 1 S_a_b = 1 S_b_a = 1 S_b_b = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} tmp in
  compile_expect_error_code ~code:"E383" ~contains:"col" src;
  Sys.remove tmp

(* A `read(...)` table with no index dimensions is the scalar-via-table
   mistake: tables hold indexed data (>=1 dimension), so an
   externally-computed scalar belongs in a parameter (params.toml / --params),
   not a table read. E222 must name that seam rather than letting the loader
   trip a confusing column/file error. *)
let test_scalar_read_table_e222 () =
  compile_expect_error_code ~code:"E222" ~contains:"parameter" {|
    time_unit = 'days
    compartments { S, I }
    parameters { beta : rate }
    tables { mu = read("rates.tsv") }
    transitions { recover : I --> S @ beta * I }
    init { S = 1  I = 0 }
    simulate { from = 0 'days  to = 1 'days }
  |}

let test_table_no_unit_annotation_leaves_values_alone () =
  (* No unit literal on the table = no scaling; dimcheck infers dim from use. *)
  let src = {|
    time_unit = 'days
    dimensions { group = [a, b] }
    compartments { S }
    stratify(by = group)
    parameters { beta : rate }
    tables { C[a: group, b: group] : positive = [[1.0, 0.5], [0.5, 1.0]] }
    let N = S_a + S_b
    transitions {
      dummy[g in group] : S[g] -->   @ beta * C[g, g] * S[g]
    }
    init { S_a = 1 S_b = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let tbl = List.find (fun (t : Ir.table) -> t.Ir.name = "C") m.Ir.tables in
  assert_inline_const ~epsilon:1e-12 tbl 0 1.0;
  assert_inline_const ~epsilon:1e-12 tbl 1 0.5;
  assert_inline_const ~epsilon:1e-12 tbl 2 0.5;
  assert_inline_const ~epsilon:1e-12 tbl 3 1.0

(* ── Table cell kinds in IR ──────────────────────────────────────────────────
   `tables { x[dim] : kind [unit]? = [...] }` stamps every table with its
   mandatory `Ir.param_kind`, so a per-bin rate table drives a transition rate
   position without tripping E300. Omitting the kind is refused with E128. *)

let test_table_cell_type_rate_parses_and_stamps_ir () =
  (* rate 'per_day annotation on a 1-D age table — the typhoid aging-rate motivator. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [a02, a25, a510, a1015, a15] }
    compartments { S, I }
    stratify(by = age)
    parameters { gamma : rate }
    tables {
      aging_rate[age] : rate 'per_day = [
        1.0 / (2.0 * 365.0),
        1.0 / (3.0 * 365.0),
        1.0 / (5.0 * 365.0),
        1.0 / (5.0 * 365.0),
        0.0
      ]
    }
    let N = S_a02 + I_a02 + S_a25 + I_a25 + S_a510 + I_a510 + S_a1015 + I_a1015 + S_a15 + I_a15
    transitions {
      recovery[g in age] : I[g] --> S[g]  @ gamma * I[g]
      aging[g in age, (a, a_next) in consecutive(age)]
        : S[a] --> S[a_next]
        @ aging_rate[a] * S[a] where g == a
    }
    init { S_a02 = 100 I_a02 = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let m = compile_expect_ok src in
  let tbl = List.find (fun (t : Ir.table) -> t.Ir.name = "aging_rate") m.Ir.tables in
  Alcotest.(check string)
    "aging_rate.kind = Rate"
    "rate" (Ir.param_kind_name tbl.Ir.kind)

let test_table_cell_type_probability_parses () =
  let src = {|
    time_unit = 'days
    dimensions { age = [a, b] }
    compartments { S, I }
    stratify(by = age)
    parameters { gamma : rate }
    tables { p_severe[age] : probability = [0.1, 0.5] }
    let N = S_a + I_a + S_b + I_b
    transitions {
      recovery[g in age] : I[g] --> S[g]  @ gamma * p_severe[g] * I[g]
    }
    init { S_a = 100 I_a = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m = compile_expect_ok src in
  let tbl = List.find (fun (t : Ir.table) -> t.Ir.name = "p_severe") m.Ir.tables in
  Alcotest.(check string)
    "p_severe.kind = Probability"
    "probability" (Ir.param_kind_name tbl.Ir.kind)

let test_table_no_cell_type_annotation_remains_none () =
  (* Omitting the cell kind is now refused with E128. *)
  compile_expect_error_code ~code:"E128" ~contains:"cell kind" {|
    time_unit = 'days
    dimensions { age = [a, b] }
    compartments { S }
    stratify(by = age)
    parameters { beta : rate }
    tables { C[a: age, b: age] = [[1.0, 0.5], [0.5, 1.0]] }
    let N = S_a + S_b
    transitions {
      dummy[g in age] : S[g] -->   @ beta * C[g, g] * S[g]
    }
    init { S_a = 1 S_b = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |}

(* An `instant` cell-kind table read from a file accepts ISO-date value
   cells, resolved to internal time via origin + time_unit at compile time
   (the same parse_date_to_float path as date() literals). With origin
   2013-01-01 and time_unit = days: 2013-11-01 -> 304, 2014-03-15 -> 438. *)
let test_table_cell_kind_instant_resolves_dates () =
  let tsv = Filename.temp_file "camdl_instant" ".tsv" in
  let oc = open_out tsv in
  output_string oc "round\tsched\nr0\t2013-11-01\nr1\t2014-03-15\n";
  close_out oc;
  let src = Printf.sprintf {|
    time_unit = 'days
    origin = date("2013-01-01")
    dimensions { round = [r0, r1] }
    compartments { S, V }
    parameters { r : rate in [0.0, 1.0]  vc : probability in [0.0, 1.0] }
    tables { sched[round] : instant = read("%s") }
    transitions { waste : S --> V @ r * S }
    interventions {
      sia[k in round] : transfer(fraction = vc, from = S, to = V) at [ sched[k] ]
    }
    init { S = 1000 }
    simulate { from = origin  to = add_calendar_years(origin, 2) }
  |} tsv in
  let m = compile_expect_ok src in
  Sys.remove tsv;
  let tbl = List.find (fun (t : Ir.table) -> t.Ir.name = "sched") m.Ir.tables in
  Alcotest.(check string) "sched kind" "instant" (Ir.param_kind_name tbl.Ir.kind);
  let vals =
    match tbl.Ir.values with
    | Ir.Scalars exprs ->
        List.map (function
          | Ir.Const f -> f
          | _ -> Alcotest.fail "expected compile-resolved Const cells") exprs
    | Ir.Lists _ -> Alcotest.fail "expected scalar (resolved) table values, got Lists"
    | Ir.External _ -> Alcotest.fail "expected scalar (resolved) table values, got External"
  in
  Alcotest.(check (list (float 1e-9)))
    "ISO date cells resolve to day-offsets via origin" [ 304.0; 438.0 ] vals

(* Negative control: a date cell in an instant table with no top-level
   `origin` cannot be resolved — it is a hard error (E209), never a silent
   0. Proves the date branch is gated on the anchor, so the positive test
   above is non-vacuous. *)
let test_table_cell_kind_instant_needs_origin () =
  let tsv = Filename.temp_file "camdl_instant_noorigin" ".tsv" in
  let oc = open_out tsv in
  output_string oc "round\tsched\nr0\t2013-11-01\n";
  close_out oc;
  let src = Printf.sprintf {|
    time_unit = 'days
    dimensions { round = [r0] }
    compartments { S, V }
    parameters { r : rate in [0.0, 1.0]  vc : probability in [0.0, 1.0] }
    tables { sched[round] : instant = read("%s") }
    transitions { waste : S --> V @ r * S }
    interventions {
      sia[k in round] : transfer(fraction = vc, from = S, to = V) at [ sched[k] ]
    }
    init { S = 1000 }
    simulate { from = 0 'days  to = 730 'days }
  |} tsv in
  compile_expect_error_code ~code:"E209" ~contains:"origin" src;
  Sys.remove tsv

let with_dim_check_enabled f =
  let prev = !Compiler.no_dim_check in
  Compiler.no_dim_check := false;
  Fun.protect ~finally:(fun () -> Compiler.no_dim_check := prev) f

let test_table_cell_type_dim_check_passes_in_rate_position () =
  (* gh#32 motivator: with `rate 'per_day` annotation the dim checker must accept
     `aging_rate[a] * S[a]` as P*T^-1 (population-level rate). *)
  let src = {|
    time_unit = 'days
    dimensions { age = [a02, a25, a510] }
    compartments { S, I }
    stratify(by = age)
    parameters { gamma : rate }
    tables {
      aging_rate[age] : rate 'per_day = [
        1.0 / (2.0 * 365.0),
        1.0 / (3.0 * 365.0),
        0.0
      ]
    }
    let N = S_a02 + I_a02 + S_a25 + I_a25 + S_a510 + I_a510
    transitions {
      recovery[g in age] : I[g] --> S[g]  @ gamma * I[g]
      aging_a02 : S[a02] --> S[a25]   @ aging_rate[a02] * S[a02]
      aging_a25 : S[a25] --> S[a510]  @ aging_rate[a25] * S[a25]
    }
    init { S_a02 = 100 I_a02 = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  with_dim_check_enabled (fun () ->
    match Compiler.compile ~name:"test_cell_type_dim" src with
    | Ok _    -> ()
    | Error e -> Alcotest.failf "expected dim-check pass, got: %s" e)

let test_table_cell_type_ir_round_trips_through_serde () =
  (* Compile a model with `rate 'per_day`, serialise to JSON, deserialise,
     confirm the kind survives the round trip. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [a, b] }
    compartments { S, I }
    stratify(by = age)
    parameters { gamma : rate }
    tables { aging[age] : rate 'per_day = [0.001, 0.002] }
    let N = S_a + I_a + S_b + I_b
    transitions {
      recovery[g in age] : I[g] --> S[g]  @ gamma * I[g]
    }
    init { S_a = 100 I_a = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m = compile_expect_ok src in
  let json = Serde.model_to_string m in
  let m2 = match Serde.model_of_string json with
    | Ok m -> m
    | Error e -> Alcotest.failf "round-trip parse failed: %s" e
  in
  let tbl = List.find (fun (t : Ir.table) -> t.Ir.name = "aging") m2.Ir.tables in
  Alcotest.(check string)
    "round-tripped kind"
    "rate" (Ir.param_kind_name tbl.Ir.kind)

(* ── Let-binding extraction (language spec §25.1) ───────────────────────────
   A `let` that reads no parameter, such as `let N = S + I + R`, is a shared
   binding: listed once under `model.bindings` and read through `BindingRef`
   at each use, not inlined. *)

(** Walk an Ir.expr and collect all Pop compartment names. *)
let rec collect_pops = function
  | Ir.Const _ | Ir.UnitLiteral _ | Ir.Param _ | Ir.ConstRef _ | Ir.Time | Ir.Dt | Ir.Projected | Ir.ObsColumnRef _ | Ir.ObsFlowRef _
  | Ir.ObsAnchor _ -> []
  | Ir.Pop name -> [name]
  | Ir.PopSum names -> names
  | Ir.BinOp b -> collect_pops b.left @ collect_pops b.right
  | Ir.UnOp u  -> collect_pops u.arg
  | Ir.Cond c  -> collect_pops c.pred @ collect_pops c.then_ @ collect_pops c.else_
  | Ir.TimeFunc _ | Ir.ForcingBasis _ -> []
  | Ir.TableLookup (_, idx) -> List.concat_map collect_pops idx
  | Ir.UncheckedDim u -> collect_pops u.inner
  | Ir.Reduce terms -> List.concat_map collect_pops terms
  | Ir.BindingRef _ -> []
  | Ir.PerEvalRef _ -> []

let test_let_binding_is_extracted () =
  let src = {|
    compartments { S, I, R }
    let N = S + I + R
    parameters { beta : rate  gamma : rate }
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let m = compile_expect_ok src in
  let open Ir in
  (* A state-only `let` is hoisted once into `model.bindings` and the rate
     references it via `BindingRef`. Extraction changes the IR shape, not the
     model's meaning. *)
  let n_binding = List.find_opt (fun (b : binding) -> b.bname = "N") m.bindings in
  Alcotest.(check bool) "let N extracted into model.bindings" true (n_binding <> None);
  (match n_binding with
   | Some b ->
     let body = collect_pops b.bexpr in
     let has s = List.mem s body in
     Alcotest.(check bool) "binding body sums S" true (has "S");
     Alcotest.(check bool) "binding body sums I" true (has "I");
     Alcotest.(check bool) "binding body sums R" true (has "R")
   | None -> ());
  (* The infection rate references N via BindingRef; its own Pop leaves
     are just the numerator S and I. collect_pops maps BindingRef to no
     leaves, so R (only in N) must not appear in the rate itself. *)
  let infection = List.find (fun (t : transition) -> t.name = "infection") m.transitions in
  let pops = collect_pops infection.rate in
  Alcotest.(check bool) "rate numerator references S" true (List.mem "S" pops);
  Alcotest.(check bool) "rate numerator references I" true (List.mem "I" pops);
  Alcotest.(check bool) "N is a BindingRef, not inlined (no R in rate)" false (List.mem "R" pops)

(* ── Stratification count invariant ──────────────────────────────────────────
   `stratify(by = dim)` with N compartments and |dim|=K levels expands to N×K
   compartments. *)

let test_stratification_compartment_count () =
  let src = {|
    compartments { S, I, R }
    dimensions { age = [child, adult, elder] }
    stratify(by = age)
    parameters { beta : rate  gamma : rate }
    let N = S + I + R
    transitions {
      infection[a in age] : S[a] --> I[a]  @ beta * S[a] * I[a] / N
      recovery[a in age]  : I[a] --> R[a]  @ gamma * I[a]
    }
    init { S_child = 100  I_child = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let m = compile_expect_ok src in
  (* 3 compartments × 3 age levels = 9 *)
  Alcotest.(check int) "3 compartments × 3 strata = 9" 9 (List.length m.compartments);
  (* 2 transitions × 3 age levels = 6 *)
  Alcotest.(check int) "2 transitions × 3 strata = 6" 6 (List.length m.transitions);
  (* All expected names present *)
  let names = List.map (fun (c : Ir.compartment) -> c.name) m.compartments in
  List.iter (fun n ->
    Alcotest.(check bool) (Printf.sprintf "compartment %s exists" n) true (List.mem n names)
  ) ["S_child"; "S_adult"; "S_elder"; "I_child"; "I_adult"; "I_elder";
     "R_child"; "R_adult"; "R_elder"]

(* ── Incidence positional vs named indexing ──────────────────────────────────
   Both `incidence(transition[stratum])` and `incidence(transition[dim = v])`
   sum over unspecified dimensions. The positional form binds by declaration
   order; named by dim name. Both must produce the same IR shape when the
   positional index targets the same dimension. *)

let test_incidence_positional_and_named_produce_equal_projections () =
  (* Same observation written both ways; assert the IR projection
     structures are identical. *)
  let src_positional = {|
    compartments { S, I, R }
    dimensions { patch = [north, south] }
    stratify(by = patch)
    parameters { beta : rate  gamma : rate  rho : probability }
    let N_north = S_north + I_north + R_north
    let N_south = S_south + I_south + R_south
    transitions {
      infection[p in patch] : S[p] --> I[p]  @ beta * S[p] * I[p]
      recovery[p in patch]  : I[p] --> R[p]  @ gamma * I[p]
    }
    init { S_north = 100  I_north = 1 }
    simulate { from = 0 'days  to = 10 'days }
    observations {
      north_cases {
        columns       { time : time, north_cases : count }
        covers        = closing_at(time, 1 'days)
        projected  = incidence(recovery[north])
        emit_schedule = every 1 'days
        north_cases ~ poisson(rate = rho * projected)
      }
    }
  |} in
  let src_named = {|
    compartments { S, I, R }
    dimensions { patch = [north, south] }
    stratify(by = patch)
    parameters { beta : rate  gamma : rate  rho : probability }
    let N_north = S_north + I_north + R_north
    let N_south = S_south + I_south + R_south
    transitions {
      infection[p in patch] : S[p] --> I[p]  @ beta * S[p] * I[p]
      recovery[p in patch]  : I[p] --> R[p]  @ gamma * I[p]
    }
    init { S_north = 100  I_north = 1 }
    simulate { from = 0 'days  to = 10 'days }
    observations {
      north_cases {
        columns       { time : time, north_cases : count }
        covers        = closing_at(time, 1 'days)
        projected  = incidence(recovery[patch = north])
        emit_schedule = every 1 'days
        north_cases ~ poisson(rate = rho * projected)
      }
    }
  |} in
  let m_pos = compile_expect_ok src_positional in
  let m_nam = compile_expect_ok src_named in
  let obs_pos = List.hd m_pos.observations in
  let obs_nam = List.hd m_nam.observations in
  (* Serialize both projections and compare — easier than deep-matching. *)
  let pos_proj = Yojson.Safe.to_string (Serde.projection_to_json obs_pos.projection) in
  let nam_proj = Yojson.Safe.to_string (Serde.projection_to_json obs_nam.projection) in
  Alcotest.(check string)
    "positional and named projections produce identical IR"
    pos_proj nam_proj

(* ── consecutive() pair count ────────────────────────────────────────────────
   `(s, s_next) in consecutive(dim)` pairs adjacent levels
   only — k levels → k-1 transitions. Common pitfall: an off-by-one where k
   transitions get emitted, or a cross-product k² (every (s, t) pair). *)

let test_consecutive_pair_count () =
  (* 3 erlang sub-stages → 2 progression transitions (e1→e2, e2→e3).
     Final exit (e3 → I) is a separate transition. *)
  let src = {|
    compartments { S, E, I, R }
    dimensions { erlang_E = [e1, e2, e3] }
    stratify(by = erlang_E, only = [E])
    parameters { beta : rate  sigma : rate  gamma : rate }
    let N = S + E_e1 + E_e2 + E_e3 + I + R
    transitions {
      infection : S --> E_e1  @ beta * S * I / N
      progression[(s, s_next) in consecutive(erlang_E)]
        : E[s] --> E[s_next]
        @ 3.0 * sigma * E[s]
      exit : E_e3 --> I  @ 3.0 * sigma * E_e3
      recovery : I --> R  @ gamma * I
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let m = compile_expect_ok src in
  (* Count transitions whose name starts with "progression" — the
     consecutive expansion should produce exactly k-1 = 2 (for k=3). *)
  let progression_count = List.length
    (List.filter (fun (t : Ir.transition) ->
      String.length t.name >= 11 && String.sub t.name 0 11 = "progression"
    ) m.transitions) in
  Alcotest.(check int) "consecutive(k=3) → k-1 = 2 progression transitions"
    2 progression_count;
  (* Total: 1 infection + 2 progression + 1 exit + 1 recovery = 5 *)
  Alcotest.(check int) "total transition count" 5 (List.length m.transitions)

(* ── Intervention expansion ─────────────────────────────────────────────────
   Compile a model with an intervention. Assert it appears in model.interventions. *)

let test_intervention_expansion () =
  let src = {|
    compartments { S, V, I, R }
    parameters {
      beta  : rate
      gamma : rate
      N0    : count
      I0    : count
    }
    let N = S + V + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init {
      S = N0 - I0
      I = I0
    }
    interventions {
      sia : transfer(fraction = 0.8, from = S, to = V) at [30, 60]
    }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  match Compiler.compile ~name:"test_interv" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    Alcotest.(check int) "one intervention" 1 (List.length m.Ir.interventions);
    let iv = List.hd m.Ir.interventions in
    Alcotest.(check string) "intervention name" "sia" iv.Ir.name;
    (match iv.Ir.fire with
     | Ir.Scheduled (Ir.AtTimes ts) ->
       Alcotest.(check int) "two fire times" 2 (List.length ts)
     | _ -> Alcotest.fail "expected AtTimes schedule");
    Alcotest.(check int) "one action" 1 (List.length iv.Ir.actions);
    (match List.hd iv.Ir.actions with
     | Ir.FractionTransfer ft ->
       Alcotest.(check string) "src=S" "S" ft.Ir.src;
       Alcotest.(check (option string)) "dst=V" (Some "V") ft.Ir.dst
     | _ -> Alcotest.fail "expected FractionTransfer action")

(* gh#49: `transfer(count = N, ...)` was rejected by the parser even
   though the spec, expander, and Rust runtime all supported it. The
   `count` token is reserved as a parameter type annotation, so it
   never matched the parser's `IDENT EQ expr` fallthrough. Verify the
   `COUNT EQ expr` clause in `transfer_kwarg` lets `count` reach
   the expander, where it correctly emits `Ir.AbsoluteTransfer`. *)
let test_intervention_transfer_count_kwarg () =
  let src = {|
    compartments { S, V, I, R }
    parameters {
      beta  : rate
      gamma : rate
      N0    : count
      I0    : count
      vrate : count
    }
    let N = S + V + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init {
      S = N0 - I0
      I = I0
    }
    interventions {
      routine_vax : transfer(count = vrate, from = S, to = V) at [30, 60, 90]
    }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  match Compiler.compile ~name:"test_count_kwarg" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    Alcotest.(check int) "one intervention" 1 (List.length m.Ir.interventions);
    let iv = List.hd m.Ir.interventions in
    Alcotest.(check string) "intervention name" "routine_vax" iv.Ir.name;
    Alcotest.(check int) "one action" 1 (List.length iv.Ir.actions);
    (match List.hd iv.Ir.actions with
     | Ir.AbsoluteTransfer at ->
       Alcotest.(check string) "src=S" "S" at.Ir.src;
       Alcotest.(check (option string)) "dst=V" (Some "V") at.Ir.dst
     | Ir.FractionTransfer _ ->
       Alcotest.fail "got FractionTransfer; expected AbsoluteTransfer \
                      (count kwarg should not produce fraction-flavoured IR)"
     | _ -> Alcotest.fail "expected AbsoluteTransfer action")

(* Multi-set: a block intervention with several `COMP = EXPR` assignments must
   keep all of them (spec §13: "one or more assignments"). Before the fix, ast
   `ivaction` was a single action and the parser fold kept only the last,
   silently dropping the rest — a wrong compiled model for a documented feature. *)
let test_intervention_multi_set () =
  let src = {|
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    interventions {
      shock : { S = S - 100  I = I + 100  at = [30] }
    }
    simulate { from = 0 'days  to = 60 'days }
  |} in
  let m = compile_expect_ok src in
  Alcotest.(check int) "one intervention" 1 (List.length m.Ir.interventions);
  let iv = List.hd m.Ir.interventions in
  Alcotest.(check int) "both set actions kept" 2 (List.length iv.Ir.actions);
  let targets = List.filter_map (function
    | Ir.Set s -> Some s.Ir.compartment
    | _ -> None) iv.Ir.actions in
  Alcotest.(check (list string)) "targets S then I, in source order"
    ["S"; "I"] targets

(* Indexed `set` and `add` targets in effect families. A family's binders may
   appear on the left of
   a `set` and in an `add` target, including a `c in compartments` binder; each
   instance names exactly one expanded cell. *)
let indexed_effects_src ?(by_vx = false) body =
  let strat, trans, init =
    if by_vx then
      "stratify(by = age)\n    stratify(by = vx)",
      "recover[a in age, v in vx] : I[a, v] --> S[a, v] @ gamma * I[a, v]",
      "S[a in age, v in vx] = 100  I[a in age, v in vx] = 1"
    else
      "stratify(by = age)",
      "recover[a in age] : I[a] --> S[a] @ gamma * I[a]",
      "S[a in age] = 100  I[a in age] = 1"
  in
  Printf.sprintf {|
    time_unit = 'years
    compartments { S, I }
    dimensions { age = [a0, a1, a2]  vx = [never, vac] }
    %s
    parameters { gamma : rate }
    transitions { %s }
    init { %s }
    %s
    simulate { from = 0 'years  to = 3 'years }
  |} strat trans init body

(* Every Set action in the model, as (event name, target, cells the value reads). *)
let set_actions (m : Ir.model) =
  let rec pops (e : Ir.expr) = match e with
    | Ir.Pop c -> [c]
    | Ir.BinOp { left; right; _ } -> pops left @ pops right
    | Ir.UnOp { arg; _ } -> pops arg
    | _ -> []
  in
  List.concat_map (fun (iv : Ir.intervention) ->
    List.filter_map (function
      | Ir.Set s -> Some (iv.Ir.name, s.Ir.compartment, pops s.Ir.value)
      | _ -> None) iv.Ir.actions) m.Ir.interventions

let test_indexed_set_family_expands_per_cell () =
  let m = compile_expect_ok (indexed_effects_src
    {|events { double[c in compartments, a in age] : { c[a] = 2 * c[a]  at = [1] } }|}) in
  let got = List.sort compare (List.map (fun (_, tgt, reads) -> (tgt, reads)) (set_actions m)) in
  let want = List.sort compare (List.concat_map (fun c ->
    List.map (fun a -> let cell = c ^ "_" ^ a in (cell, [cell])) ["a0"; "a1"; "a2"]) ["S"; "I"]) in
  Alcotest.(check (list (pair string (list string))))
    "one set per (compartment, age) cell, each reading its own cell" want got;
  Alcotest.(check bool) "family instances share base_name 'double'" true
    (List.for_all (fun (iv : Ir.intervention) -> iv.Ir.base_name = Some "double")
       m.Ir.interventions)

let test_indexed_set_where_filters () =
  let m = compile_expect_ok (indexed_effects_src
    {|events { reset[c in compartments, a in age] : { c[a] = 0  at = [1] } where a != a0 }|}) in
  let tgts = List.sort compare (List.map (fun (_, t, _) -> t) (set_actions m)) in
  Alcotest.(check (list string)) "no a0 targets"
    ["I_a1"; "I_a2"; "S_a1"; "S_a2"] tgts

let test_indexed_set_literal_compartment () =
  let m = compile_expect_ok (indexed_effects_src
    {|events { seed[a in age] : { I[a] = 5  at = [1] } }|}) in
  let tgts = List.sort compare (List.map (fun (_, t, _) -> t) (set_actions m)) in
  Alcotest.(check (list string)) "I cells only" ["I_a0"; "I_a1"; "I_a2"] tgts

let test_indexed_set_named_indices () =
  let m = compile_expect_ok (indexed_effects_src ~by_vx:true
    {|events { mark[a in age, v in vx] : { S[vx = v, age = a] = 1  at = [1] } }|}) in
  let tgts = List.sort compare (List.map (fun (_, t, _) -> t) (set_actions m)) in
  Alcotest.(check (list string)) "named indices placed in declared order (age, vx)"
    ["S_a0_never"; "S_a0_vac"; "S_a1_never"; "S_a1_vac"; "S_a2_never"; "S_a2_vac"] tgts

let test_indexed_set_mixed_indices_rejected () =
  compile_expect_error_code ~code:"E326" ~contains:"mixes positional and named"
    (indexed_effects_src ~by_vx:true
       {|events { mark[a in age, v in vx] : { S[a, vx = v] = 1  at = [1] } }|})

let test_indexed_set_underindexed_rejected () =
  compile_expect_error_code ~code:"E265" ~contains:"vx"
    (indexed_effects_src ~by_vx:true
       {|events { reset[a in age] : { S[a] = 0  at = [1] } }|})

let test_indexed_add_family () =
  let m = compile_expect_ok (indexed_effects_src
    {|events { seed[a in age] : add(I[a], 5) at [1] }|}) in
  let tgts = List.sort compare (List.concat_map (fun (iv : Ir.intervention) ->
    List.filter_map (function
      | Ir.AddAction a -> Some a.Ir.add_compartment
      | _ -> None) iv.Ir.actions) m.Ir.interventions) in
  Alcotest.(check (list string)) "one add per I cell" ["I_a0"; "I_a1"; "I_a2"] tgts

(* Collecting diagnostics (`camdlc check`) must not build the state Jacobian
   ([rate_state_grad]). It emits no diagnostic, and it is the one pass whose
   cost grows with transitions x compartments: on this all-to-all age-coupled
   SIR with 200 ages it took about 7 s, while every other pass takes well under
   a tenth of that. The 2 s bound leaves a wide margin on either side, so a
   slow machine does not make it flaky; a regression that brings the Jacobian
   back into `check` overshoots it many times over. *)
let test_check_skips_state_jacobian () =
  let n = 200 in
  let levels = String.concat ", " (List.init n (Printf.sprintf "g%d")) in
  let src = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    dimensions { age = [%s] }
    stratify(by = age)
    parameters { beta : rate  gamma : rate }
    let N[a in age] = S[a] + I[a] + R[a]
    let prev[a in age] = sum(b in age, I[b] / N[b])
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * prev[a] * S[a]
      recovery[a in age]  : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 990  I[a in age] = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} levels in
  let before = !Compiler.no_state_grad in
  let t0 = Unix.gettimeofday () in
  let diags = Compiler.collect_diagnostics ~name:"check_scaling" src in
  let dt = Unix.gettimeofday () -. t0 in
  Alcotest.(check int) "the model is clean" 0
    (List.length (List.filter (fun (d : Diagnostics.diagnostic) ->
       d.Diagnostics.severity = Diagnostics.Error) diags));
  Alcotest.(check bool) "the caller's state-Jacobian setting is restored" before
    !Compiler.no_state_grad;
  if dt > 2.0 then
    Alcotest.failf "collecting diagnostics took %.2f s on a %d-age model: the state \
                    Jacobian is being built again" dt n

(* A block intervention with a schedule but no action is an author error, not
   a silent no-op: a located E296 that names the problem, rather than an E261
   ("transfer missing from/to") from an empty default transfer. *)
let test_intervention_no_action () =
  let src = {|
    compartments { S, I }
    parameters { beta : rate }
    transitions { infection : S --> I @ beta * S }
    init { S = 1000  I = 1 }
    interventions {
      noop : { at = [30] }
    }
    simulate { from = 0 'days  to = 60 'days }
  |} in
  compile_expect_error_code ~code:"E296" ~contains:"noop" src

(* Indexed references resolve arity three ways (table E202, shaped-let E273,
   compartment E287); for a let, a forcing and a parameter the expander emits
   a located E299. Unguarded, an over-indexed let silently dropped the
   extra index and an over-indexed forcing/param name-mangled to a bad (often
   unlocated) error. *)
let test_indexed_let_arity () =
  let src = {|
    dimensions { patch = [north, south] }
    compartments { S, I, R }
    stratify(by = patch)
    parameters { beta : rate  gamma : rate }
    let N[p in patch] = S[p] + I[p] + R[p]
    transitions {
      infection[p in patch] : S[p] --> I[p] @ beta * S[p] * I[p] / N[p, south]
      recovery[p in patch]  : I[p] --> R[p] @ gamma * I[p]
    }
    init { S[p in patch] = 1000  I[p in patch] = 1 }
    simulate { from = 0 'days  to = 60 'days }
  |} in
  compile_expect_error_code ~code:"E299" ~contains:"N" src

let test_indexed_forcing_arity () =
  let src = {|
    dimensions { patch = [north, south] }
    compartments { S, I }
    stratify(by = patch)
    parameters { beta : rate }
    forcing {
      seasonal[p in patch] : sinusoidal 'ratio {
        amplitude = 0.1
        period    = 365
        phase     = 0
        baseline  = 1.0
      }
    }
    transitions {
      infection[p in patch] : S[p] --> I[p] @ beta * seasonal[p, south] * S[p]
    }
    init { S[p in patch] = 1000  I[p in patch] = 1 }
    simulate { from = 0 'days  to = 60 'days }
  |} in
  compile_expect_error_code ~code:"E299" ~contains:"seasonal" src

(* ── gh#616: observation-anchored piecewise breakpoints ──────────────────── *)

let anchored_forcing_src body = Printf.sprintf {|
    compartments { S, I }
    parameters { beta : rate  gamma : rate }
    forcing {
      ramp : piecewise 'ratio {
%s
      }
    }
    transitions {
      infection : S --> I @ beta * ramp * S * I / (S + I)
      recovery  : I --> S @ gamma * I
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 200 'days }
  |} body

(* A knot list may mix literal times and anchors; each anchor lowers to a
   symbolic `ObsAnchor` with the offset already folded to model time units, so
   the compiled model carries no data dependence beyond the anchor itself. *)
let test_anchored_breakpoints () =
  let m = compile_expect_ok (anchored_forcing_src
    "        breakpoints = [30 'days, last_obs, last_obs + 2 'weeks]\n\
    \        values      = [1.0, 0.8, 0.6, 0.4]") in
  let tf = List.hd m.Ir.time_functions in
  match tf.Ir.kind with
  (* The literal knot keeps its usual lowering (a unit literal); only the
     anchored entries become `ObsAnchor`. *)
  | Ir.Piecewise { breakpoints = [ Ir.UnitLiteral { value = 30.0; _ };
                                   Ir.ObsAnchor { anchor = Ir.AnchorLast; offset = o0 };
                                   Ir.ObsAnchor { anchor = Ir.AnchorLast; offset = o1 } ]; _ } ->
    Alcotest.(check (float 1e-12)) "bare last_obs has zero offset" 0.0 o0;
    Alcotest.(check (float 1e-12)) "last_obs + 2 'weeks folds to 14 days" 14.0 o1
  | Ir.Piecewise { breakpoints; _ } ->
    Alcotest.failf "unexpected breakpoints: %s"
      (String.concat ", " (List.map Pp_expr.to_string breakpoints))
  | _ -> Alcotest.fail "expected a Piecewise forcing"

(* The interception is scoped to `breakpoints`. `values` shares the reader that
   six other keys use, and an anchor there is a value, not a time — so it must
   stay an unknown name (E100), not silently become a knot. *)
let test_anchor_in_values_is_unknown () =
  compile_expect_error_code ~code:"E100" ~contains:"last_obs"
    (anchored_forcing_src
      "        breakpoints = [30 'days]\n\
      \        values      = [1.0, last_obs]")

(* Same grammar as every other anchor position: a bare-number offset is E335. *)
let test_anchored_breakpoint_bare_offset_rejected () =
  compile_expect_error_code ~code:"E335" ~contains:"duration unit"
    (anchored_forcing_src
      "        breakpoints = [last_obs - 7]\n\
      \        values      = [1.0, 0.5]")

(* And an anchor buried in a larger expression is E335, not a silent literal. *)
let test_anchored_breakpoint_arithmetic_rejected () =
  compile_expect_error_code ~code:"E335" ~contains:"whole term"
    (anchored_forcing_src
      "        breakpoints = [2 * last_obs]\n\
      \        values      = [1.0, 0.5]")

(* ── gh#616: observation-anchored simulate horizons ──────────────────────── *)

(* `extra` is spliced after the transitions; `sim_to` is the horizon expression. *)
let anchored_horizon_src ?(extra = "") sim_to = Printf.sprintf {|
    compartments { S, I }
    parameters { beta : rate  gamma : rate }
    transitions {
      infection : S --> I @ beta * S * I / (S + I)
      recovery  : I --> S @ gamma * I
    }
%s
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = %s }
  |} extra sim_to

(* The anchor rides in `t_end_anchor`; `t_end` is baked NaN, deliberately. A
   placeholder number would compare equal to another placeholder and silently
   satisfy every equality-based horizon guard downstream (the gh#561 class);
   NaN makes each of them fail closed. *)
let test_anchored_horizon_bakes_nan () =
  let m = compile_expect_ok (anchored_horizon_src "last_obs + 4 'weeks") in
  (match m.Ir.simulation.Ir.t_end_anchor with
   | Some { anchor = Ir.AnchorLast; offset } ->
     Alcotest.(check (float 1e-12)) "4 'weeks folds to 28 days" 28.0 offset
   | _ -> Alcotest.fail "expected simulation.t_end_anchor = last_obs + 28");
  Alcotest.(check bool) "the baked t_end is NaN, not a placeholder number"
    true (Float.is_nan m.Ir.simulation.Ir.t_end)

(* `from = first_obs - 7 'days`: the start rides in `t_start_anchor`, and
   `t_start` and every start derived from it (output and emit grids, a
   recurring schedule with no `from`) are baked NaN; a recurring schedule's own
   `from` stays a number. The runtime moves exactly the NaN ones. *)
let anchored_start_src = {|
    compartments { S, I }
    parameters { beta : rate  gamma : rate }
    transitions {
      infection : S --> I @ beta * S * I / (S + I)
      recovery  : I --> S @ gamma * I
    }
    interventions {
      defaulted : transfer(fraction = 0.1, from = S, to = I) { every = 30 'days  to = 90 'days }
      declared  : transfer(fraction = 0.1, from = S, to = I) {
        every = 30 'days  from = 3 'days  to = 90 'days
      }
    }
    observations {
      cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection)
        emit_schedule = every 7 'days
        cases         ~ poisson(rate = projected)
      }
    }
    output { trajectories { every = 7 'days } }
    init { S = 990  I = 10 }
    simulate { from = first_obs - 7 'days  to = 100 'days }
  |}

let test_anchored_start_bakes_nan () =
  let m = compile_expect_ok anchored_start_src in
  (match m.Ir.simulation.Ir.t_start_anchor with
   | Some { anchor = Ir.AnchorFirst; offset } ->
     Alcotest.(check (float 1e-12)) "7 'days folds to -7" (-7.0) offset
   | _ -> Alcotest.fail "expected simulation.t_start_anchor = first_obs - 7");
  Alcotest.(check bool) "t_start is NaN" true (Float.is_nan m.Ir.simulation.Ir.t_start);
  (match m.Ir.output.Ir.times with
   | Ir.OutRegular r -> Alcotest.(check bool) "output start NaN" true (Float.is_nan r.start)
   | _ -> Alcotest.fail "regular output");
  List.iter (fun (o : Ir.observation_model) ->
    match o.emit_schedule with
    | Some (Ir.ObsRegular r) -> Alcotest.(check bool) "emit start NaN" true (Float.is_nan r.start)
    | _ -> Alcotest.fail "regular emit schedule") m.Ir.observations;
  let start_of name =
    match (List.find (fun (iv : Ir.intervention) -> iv.name = name) m.Ir.interventions).fire with
    | Ir.Scheduled (Ir.Recurring r) -> r.start
    | _ -> Alcotest.fail "recurring" in
  Alcotest.(check bool) "a defaulted recurring start is NaN" true (Float.is_nan (start_of "defaulted"));
  Alcotest.(check (float 1e-12)) "a declared recurring start stays" 3.0 (start_of "declared")

(* A literal horizon is untouched — the anchor field stays absent. *)
let test_literal_horizon_carries_no_anchor () =
  let m = compile_expect_ok (anchored_horizon_src "80 'days") in
  Alcotest.(check bool) "no anchor" true (m.Ir.simulation.Ir.t_end_anchor = None);
  Alcotest.(check (float 1e-12)) "t_end is the literal" 80.0 m.Ir.simulation.Ir.t_end

(* A scenario may anchor its own horizon, on the same terms. *)
let test_anchored_scenario_horizon () =
  let src = anchored_horizon_src ~extra:{|
    scenarios {
      forecast {
        simulate { to = last_obs + 8 'weeks }
        set = { beta = 0.3 }
      }
    }
  |} "80 'days" in
  let m = compile_expect_ok src in
  let p = List.hd m.Ir.presets in
  (match p.Ir.preset_t_end_anchor with
   | Some { anchor = Ir.AnchorLast; offset } ->
     Alcotest.(check (float 1e-12)) "8 'weeks folds to 56 days" 56.0 offset
   | _ -> Alcotest.fail "expected preset_t_end_anchor = last_obs + 56");
  Alcotest.(check bool) "the preset's baked t_end is NaN"
    true (match p.Ir.preset_t_end with Some v -> Float.is_nan v | None -> false)

(* A recurring schedule with no `to` defaults its end to the model horizon,
   which an anchored horizon cannot supply. E336 — and it must pre-empt the
   E241 (`from <= to`) that would otherwise blame the intervention's `from`. *)
let test_recurring_without_to_under_anchor_rejected () =
  let src = anchored_horizon_src ~extra:{|
    interventions {
      campaign : transfer(fraction = 0.01, from = S, to = I) {
        every = 30 'days
      }
    }
  |} "last_obs + 4 'weeks" in
  compile_expect_error_code ~code:"E336" ~contains:"campaign" src

(* Its own end, so nothing is baked from the horizon → accepted. *)
let test_recurring_with_explicit_to_under_anchor_ok () =
  let src = anchored_horizon_src ~extra:{|
    interventions {
      campaign : transfer(fraction = 0.01, from = S, to = I) {
        every = 30 'days
        from  = 0 'days
        to    = 60 'days
      }
    }
  |} "last_obs + 4 'weeks" in
  ignore (compile_expect_ok src)

(* `every … at_day …` has no `to` key at all, so E336's advice is unachievable
   there — it gets its own code and message. *)
let test_every_at_day_under_anchor_rejected () =
  let src = anchored_horizon_src ~extra:{|
    interventions {
      monthly : add(I, 5) every 30 'days at_day 1
    }
  |} "last_obs + 4 'weeks" in
  compile_expect_error_code ~code:"E337" ~contains:"monthly" src

(* A reactive policy's monitoring window is baked from the horizon, and the
   runtime guard that would catch an extension compares against that baked end
   — so under an anchor the policy would silently stop reacting. E338. *)
let test_reactive_under_anchor_rejected () =
  let src = anchored_horizon_src ~extra:{|
    observations {
      cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection)
        emit_schedule = every 7 'days
        cases         ~ poisson(rate = projected)
      }
    }
    reactive_interventions {
      surge : when observed(cases) >= 100 {
        action = transfer(fraction = 0.01, from = S, to = I)
      }
    }
  |} "last_obs + 4 'weeks" in
  compile_expect_error_code ~code:"E338" ~contains:"surge" src

let test_indexed_param_arity () =
  let src = {|
    dimensions { patch = [north, south] }
    compartments { S, I }
    stratify(by = patch)
    parameters { R0[patch] : positive  gamma : rate }
    transitions {
      infection[p in patch] : S[p] --> I[p] @ R0[p, south] * gamma * S[p]
    }
    init { S[p in patch] = 1000  I[p in patch] = 1 }
    simulate { from = 0 'days  to = 60 'days }
  |} in
  compile_expect_error_code ~code:"E299" ~contains:"R0" src

(* A stratified compartment answers to its bare base name (a PopSum aggregate)
   as well as its cells, but check_declaration_names only registered the cells —
   so a `let`/param sharing the base name silently shadowed it with no collision.
   Registering the base too makes the collision a located E278. *)
let test_stratified_base_name_collision () =
  let src = {|
    dimensions { patch = [north, south] }
    compartments { S, I, R }
    stratify(by = patch)
    parameters { beta : rate  gamma : rate }
    let R = 100
    transitions {
      infection[p in patch] : S[p] --> I[p] @ beta * S[p]
      recovery[p in patch]  : I[p] --> R[p] @ gamma * I[p]
    }
    init { S[p in patch] = 1000  I[p in patch] = 1 }
    simulate { from = 0 'days  to = 60 'days }
  |} in
  compile_expect_error_code ~code:"E278" ~contains:"R" src

(* gh#49 sibling check: the expander already validates `fraction` and
   `count` are mutually exclusive (E261). Confirm the parser fix didn't
   accidentally let both through. Uses the JSON-errors helper so the
   E261 code surfaces in the returned string (otherwise diagnostics go
   to stderr only). *)
let test_intervention_transfer_count_and_fraction_rejected () =
  let src = {|
    compartments { S, V }
    parameters {
      N0 : count
      I0 : count
    }
    transitions {}
    init { S = N0 - I0 }
    interventions {
      bad : transfer(count = 100.0, fraction = 0.5, from = S, to = V) at [10]
    }
    simulate { from = 0 'days  to = 100 'days }
  |} in
  compile_expect_error_code ~code:"E261" ~contains:"mutually exclusive" src

(* ── gh#461: action targets must name exactly one expanded compartment ──────
   `camdlc check` must not approve DSL that emits IR with a dangling or
   ambiguous action target. `set` accepted a stratified base name; `add` was
   not validated at all.                                                   ── *)

let test_set_bare_stratified_target_rejected () =
  (* `I` is a stratified family, not a single compartment — spec §13.1 says
     write the expanded name (I_child) instead. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, I }
    stratify(by = age)
    parameters { x : rate }
    transitions {}
    interventions {
      zap : { I = 0 at = [1] }
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E265" ~contains:"I_child" src

let test_add_unknown_target_rejected () =
  (* `Z` is not a declared compartment at all. *)
  let src = {|
    time_unit = 'days
    compartments { S }
    parameters { x : rate }
    transitions {}
    interventions {
      seed : add(Z, 1) at [1]
    }
    init { S = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E265" ~contains:"Z" src

let test_add_bare_stratified_target_rejected () =
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, I }
    stratify(by = age)
    parameters { x : rate }
    transitions {}
    interventions {
      seed : add(I, 1) at [1]
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E265" ~contains:"I_child" src

(* ── gh#460: bare stratified transfer expands per stratum ────────────────────
   Spec §25.10: `transfer(fraction = 0.80, from = S, to = V)` on stratified
   S and V emits one atomic transfer per cell, paired by stratum. The compiler
   routed both endpoints through `resolve_comp_name`, which accepts only a
   single `Ir.Pop`, so a bare stratified endpoint (an `Ir.PopSum`) was rejected
   with E264 and the spec's central intervention idiom did not work.        ── *)

let strat_transfer_model ?(dims = "age = [child, adult]")
    ?(strat = "stratify(by = age)") ?(init_dim = "age") action =
  Printf.sprintf {|
    time_unit = 'days
    dimensions { %s }
    compartments { S, V }
    %s
    parameters { cov : probability }
    transitions {}
    interventions {
      vacc : %s at [1]
    }
    init { S[i in %s] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} dims strat action init_dim

let transfer_pairs (m : Ir.model) name =
  let iv = List.find (fun (i : Ir.intervention) -> i.Ir.name = name) m.Ir.interventions in
  List.filter_map (function
    | Ir.FractionTransfer t -> Some (t.Ir.src, Option.value ~default:"" t.Ir.dst)
    | Ir.AbsoluteTransfer t -> Some (t.Ir.src, Option.value ~default:"" t.Ir.dst)
    | Ir.GroupedTransfer _ | Ir.Set _ | Ir.AddAction _ -> None) iv.Ir.actions

let test_bare_stratified_transfer_expands_per_stratum () =
  let src = strat_transfer_model
    "transfer(fraction = cov, from = S, to = V)" in
  match Compiler.compile ~name:"strat_transfer" src with
  | Error e -> Alcotest.failf "bare stratified transfer should expand: %s" e
  | Ok m ->
    Alcotest.(check (list (pair string string)))
      "one paired transfer per stratum, in declaration order"
      [ ("S_child", "V_child"); ("S_adult", "V_adult") ]
      (transfer_pairs m "vacc")

let test_bare_stratified_transfer_two_dimensions () =
  (* Pairing must be by stratum, not by list position — assert the full
     cartesian product lines up cell-for-cell. *)
  let src = strat_transfer_model
    ~dims:"age = [child, adult]  patch = [north, south]"
    ~strat:"stratify(by = age)\n    stratify(by = patch)"
    ~init_dim:"age, j in patch"
    "transfer(fraction = cov, from = S, to = V)" in
  match Compiler.compile ~name:"strat_transfer_2d" src with
  | Error e -> Alcotest.failf "2-D bare stratified transfer should expand: %s" e
  | Ok m ->
    let pairs = transfer_pairs m "vacc" in
    Alcotest.(check int) "4 transfers" 4 (List.length pairs);
    List.iter (fun (s, d) ->
      let strip p n =
        let pl = String.length p in
        if String.length n > pl && String.sub n 0 pl = p
        then String.sub n pl (String.length n - pl) else n in
      Alcotest.(check string)
        (Printf.sprintf "%s pairs with the same stratum" s)
        (strip "S_" s) (strip "V_" d)) pairs

let test_stratified_transfer_shape_mismatch_rejected () =
  (* S is stratified, V is not: there is no cell-to-cell pairing. *)
  let src = strat_transfer_model
    ~strat:"stratify(by = age, only = [S])"
    "transfer(fraction = cov, from = S, to = V)" in
  compile_expect_error_code ~code:"E237" ~contains:"V" src

let test_transfer_shared_level_names_across_dimensions_rejected () =
  (* Regression: the shape check must compare declared dimensions, not the
     stratum suffixes of expanded cell names. Two different dimensions sharing
     level names (`[low, high]`, `[pos, neg]`, `[urban, rural]` are ordinary in
     epi models) produce identical suffixes, so a string comparison accepts the
     pairing and transfers each age stratum into the like-named risk stratum —
     silently, with no diagnostic. Same hazard as gh#459. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [low, high]   risk = [low, high] }
    compartments { S, V }
    stratify(by = age,  only = [S])
    stratify(by = risk, only = [V])
    parameters { cov : probability }
    transitions {}
    interventions { vacc : transfer(fraction = cov, from = S, to = V) at [1] }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E237" ~contains:"risk" src

let test_missing_transfer_from_no_shape_cascade () =
  (* Regression: an absent `from =` must report only E261. Representing the
     missing kwarg as a placeholder cell made the shape check additionally
     claim `from` was "unstratified" when there was no `from` at all. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, V }
    stratify(by = age)
    parameters { cov : probability }
    transitions {}
    interventions { vacc : transfer(fraction = cov, to = V) at [1] }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"missing_from_strat" src in
  Diagnostics.json_errors_mode := false;
  (match result with
   | Ok _ -> Alcotest.fail "expected E261 but compile succeeded"
   | Error e ->
     Alcotest.(check bool) "E261 present" true  (contains_substring ~needle:"E261" e);
     Alcotest.(check bool) "no E237 cascade" false (contains_substring ~needle:"E237" e))

let test_indexed_family_bare_endpoint_rejected () =
  (* An indexed family whose transfer endpoint is bare fans out inside each
     instance, so every cell is transferred once per instance — with two strata
     and cov = 0.5 that moves 75%, not 50%. Before bare endpoints expanded at
     all this was E264, so without a guard the gh#460 feature turns a hard error
     into a wrong number. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, V }
    stratify(by = age)
    parameters { cov : probability }
    transitions {}
    interventions {
      vacc[a in age] : transfer(fraction = cov, from = S, to = V) at [1]
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E239" ~contains:"fans out" src

let test_indexed_family_indexed_endpoints_still_compile () =
  (* Positive control: the same family with binder-indexed endpoints is the
     correct form and emits exactly one transfer per instance. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, V }
    stratify(by = age)
    parameters { cov : probability }
    transitions {}
    interventions {
      vacc[a in age] : transfer(fraction = cov, from = S[a], to = V[a]) at [1]
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  match Compiler.compile ~name:"indexed_family_ok" src with
  | Error e -> Alcotest.failf "binder-indexed family should compile: %s" e
  | Ok m ->
    List.iter (fun (iv : Ir.intervention) ->
      Alcotest.(check int)
        (Printf.sprintf "%s applies exactly one transfer" iv.Ir.name)
        1 (List.length iv.Ir.actions)) m.Ir.interventions

(* gh#482: an indexed effect family whose instances resolve to the same actions
   on the same schedule applies its action once per instance — `sia[r in round]`
   with a body that never mentions `r` moved 2n, not n, and compiled clean. The
   check compares instances after expansion, so a binder used only in the
   schedule (distinct fire times) or a guard that leaves one instance stays
   legal. *)
let family482_src ?(dims = "round = [r1, r2]") ?(extra = "") ~block body =
  Printf.sprintf {|
    time_unit = 'days
    dimensions { %s }
    compartments { S, V }
    parameters { n : count%s }
    transitions { }
    %s { %s }
    init { S = 1000  V = 0 }
    simulate { from = 0 'days to = 20 'days }
  |} dims extra block body

let test_family_unused_binder_transfer_rejected () =
  compile_expect_error_code ~code:"E421" ~contains:"sia[r in round]"
    (family482_src ~block:"interventions"
       "sia[r in round] : transfer(count = n, from = S, to = V) at [10]")

let test_family_unused_binder_event_add_rejected () =
  compile_expect_error_code ~code:"E421" ~contains:"seed[r in round]"
    (family482_src ~block:"events" "seed[r in round] : add(S, 5) at [1]")

let test_family_unused_binder_set_rejected () =
  compile_expect_error_code ~code:"E421" ~contains:"reset[r in round]"
    (family482_src ~block:"interventions"
       "reset[r in round] : { S = 0.5 * S  at = [1] }")

let test_family_unused_binder_reactive_rejected () =
  let src = {|
    time_unit = 'days
    dimensions { round = [r1, r2] }
    compartments { S, I, V }
    parameters { beta : rate }
    transitions { infection : S --> I @ beta * S * I / (S + I + V) }
    observations {
      weekly {
        columns       { time : time, weekly : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection)
        emit_schedule = every 7 'days
        weekly        ~ poisson(rate = projected)
      }
    }
    reactive_interventions {
      surge[r in round] : when observed(weekly) >= 2 {
        action = add(V, 5)
      }
    }
    init { S = 1000  I = 1  V = 0 }
    simulate { from = 0 'days to = 60 'days }
  |} in
  compile_expect_error_code ~code:"E421" ~contains:"surge[r in round]" src

let test_family_partially_used_binders_name_the_idle_one () =
  (* `a` distinguishes instances and `r` does not: the message must name `r`,
     the binder that multiplies the action, and not blame `a`. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult]  round = [r1, r2] }
    compartments { S, V }
    stratify(by = age)
    parameters { n : count }
    transitions { }
    events { seed[a in age, r in round] : add(S[a], 5) at [1] }
    init { S[a in age] = 100  V[a in age] = 0 }
    simulate { from = 0 'days to = 20 'days }
  |} in
  compile_expect_error_code ~code:"E421" ~contains:"binder 'r' does not" src;
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"e421_idle_binder" src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E421"
  | Error e ->
    Alcotest.(check bool) "does not blame the distinguishing binder 'a'" false
      (contains_substring ~needle:"binder 'a'" e)

let test_family_binder_in_schedule_compiles () =
  (* The same action deliberately fired at a different time per round. *)
  let m = compile_expect_ok
    (family482_src ~block:"interventions" ~extra:"  t_round[round] : real"
       "sia[r in round] : transfer(count = n, from = S, to = V) at [t_round[r]]") in
  Alcotest.(check int) "two distinguishable instances" 2
    (List.length m.Ir.interventions)

let test_family_guard_leaving_one_instance_compiles () =
  let m = compile_expect_ok
    (family482_src ~block:"interventions"
       "sia[r in round] : transfer(count = n, from = S, to = V) at [10] \
        where r == r1") in
  Alcotest.(check int) "guard leaves one instance" 1
    (List.length m.Ir.interventions)

let test_family_guard_leaving_two_identical_rejected () =
  (* The binder appears in the guard but the guard keeps two members, which
     are still identical: a "does the binder appear anywhere" rule would pass
     this. *)
  compile_expect_error_code ~code:"E421" ~contains:"sia_r2, sia_r3"
    (family482_src ~dims:"round = [r1, r2, r3]" ~block:"interventions"
       "sia[r in round] : transfer(count = n, from = S, to = V) at [10] \
        where r != r1")

let test_family_e239_does_not_also_report_e421 () =
  (* E239 drops the bare-endpoint transfer, leaving every instance with no
     actions — identical, but only because of the earlier error. One mistake
     gets one diagnostic. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, V }
    stratify(by = age)
    parameters { cov : probability }
    transitions {}
    interventions {
      vacc[a in age] : transfer(fraction = cov, from = S, to = V) at [1]
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"e239_no_e421" src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E239"
  | Error e ->
    Alcotest.(check bool) "E239 present" true
      (contains_substring ~needle:"\"code\":\"E239\"" e);
    Alcotest.(check bool) "no E421 cascade" false
      (contains_substring ~needle:"\"code\":\"E421\"" e)

(* gh#482, transitions: a transition family whose binder its body does not use
   emits identical transitions, so the flow runs once per member —
   `inf[r in round] : S --> I @ beta * S` on unstratified S, I has a total rate
   of 2 beta S. The members are compared after expansion, as with E421. *)
let tfam_src ?(dims = "round = [r1, r2]") ?(extra = "") ~compartments
    ?(strat = "") ?(init = "S = 1000  I = 0") body =
  Printf.sprintf {|
    time_unit = 'days
    dimensions { %s }
    compartments { %s }
    %s
    parameters { beta : rate  p : probability }
    %s
    transitions { %s }
    init { %s }
    simulate { from = 0 'days to = 20 'days }
  |} dims compartments strat extra body init

let test_tfam_unused_binder_rejected () =
  compile_expect_error_code ~code:"E422" ~contains:"inf[r in round]"
    (tfam_src ~compartments:"S, I" "inf[r in round] : S --> I @ beta * S")

let test_tfam_unused_binder_branches_rejected () =
  compile_expect_error_code ~code:"E422" ~contains:"2 members (inf_r1, inf_r2)"
    (tfam_src ~compartments:"S, I, R" ~init:"S = 1000  I = 0  R = 0"
       "inf[r in round] : S --> { I : p, R : 1 - p } @ beta * S")

let test_tfam_names_only_the_idle_binder () =
  let src = tfam_src ~dims:"age = [child, adult]  round = [r1, r2]"
      ~compartments:"S, I" ~strat:"stratify(by = age)"
      ~init:"S[a in age] = 1000  I[a in age] = 0"
      "inf[a in age, r in round] : S[a] --> I[a] @ beta * S[a]" in
  compile_expect_error_code ~code:"E422" ~contains:"binder 'r' does not" src;
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"e422_idle_binder" src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E422"
  | Error e ->
    Alcotest.(check bool) "does not blame the distinguishing binder 'a'" false
      (contains_substring ~needle:"binder 'a'" e)

let test_tfam_guard_leaving_two_identical_rejected () =
  compile_expect_error_code ~code:"E422" ~contains:"inf_r2, inf_r3"
    (tfam_src ~dims:"round = [r1, r2, r3]" ~compartments:"S, I"
       "inf[r in round] : S --> I @ beta * S where r != r1")

let test_tfam_guard_leaving_one_compiles () =
  let m = compile_expect_ok
    (tfam_src ~compartments:"S, I"
       "inf[r in round] : S --> I @ beta * S where r == r1") in
  Alcotest.(check int) "one transition" 1 (List.length m.Ir.transitions)

let test_tfam_binder_in_rate_coinciding_table_compiles () =
  (* `w[r]` uses the binder and the two entries happen to be equal. The final
     IR folds both rates to `beta * S`, but the check sees them before folding,
     as lookups at different indices, so the model compiles exactly as it does
     with w = [1.0, 1.1]. Fails if the check is moved after table folding, which
     would make compilation depend on the data. *)
  let m = compile_expect_ok
    (tfam_src ~compartments:"S, I" ~extra:"tables { w[round] : positive = [1.0, 1.0] }"
       "inf[r in round] : S --> I @ beta * w[r] * S") in
  Alcotest.(check int) "two transitions" 2 (List.length m.Ir.transitions)

let test_tfam_used_coinciding_and_unused_binder_rejected () =
  (* `a` is used (through `w[a]`, whose entries coincide) and `r` is not. The
     members differing in `a` are distinct; those differing only in `r` are
     identical, and the message must name `r`. *)
  compile_expect_error_code ~code:"E422" ~contains:"binder 'r' does not"
    (tfam_src ~dims:"round = [r1, r2]  age = [child, adult]"
       ~compartments:"S, I" ~extra:"tables { w[age] : positive = [1.0, 1.0] }"
       "inf[r in round, a in age] : S --> I @ beta * w[a] * S")

let test_tfam_binder_in_parameter_compiles () =
  let m = compile_expect_ok
    (tfam_src ~compartments:"S, I" ~extra:"parameters { b[round] : rate }"
       "inf[r in round] : S --> I @ b[r] * S") in
  Alcotest.(check int) "two transitions" 2 (List.length m.Ir.transitions)

let test_tfam_earlier_error_no_e422 () =
  (* An undeclared name in the rate is the mistake; E422 must not pile on. *)
  let src = tfam_src ~compartments:"S, I"
      "inf[r in round] : S --> I @ gamma_typo * S" in
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"e422_no_cascade" src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected an undeclared-name error"
  | Error e ->
    Alcotest.(check bool) "no E422 cascade" false
      (contains_substring ~needle:"\"code\":\"E422\"" e)

let test_transfer_single_level_dimensions_rejected () =
  (* A family with exactly one cell resolves to `Ir.Pop`, not `Ir.PopSum`.
     Keying the shape on that constructor would give it no dimensions and let it
     pair with anything — the same cross-dimension pairing E237 exists to stop,
     just at cardinality 1. The shape must come from how the endpoint was
     written (bare vs indexed), not from how many cells it has. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [only_a]   risk = [only_r] }
    compartments { S, V }
    stratify(by = age,  only = [S])
    stratify(by = risk, only = [V])
    parameters { cov : probability }
    transitions {}
    interventions { vacc : transfer(fraction = cov, from = S, to = V) at [1] }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E237" ~contains:"risk" src

let test_transfer_indexed_cell_into_unstratified_compiles () =
  (* A targeted stratum draining into a pooled compartment (`S[child] -> V`,
     `S[p] -> Deaths`) is an ordinary single-cell transfer, not a fan-out. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, V }
    stratify(by = age, only = [S])
    parameters { cov : probability }
    transitions {}
    interventions { drain : transfer(fraction = cov, from = S[child], to = V) at [1] }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  match Compiler.compile ~name:"asym_transfer" src with
  | Error e -> Alcotest.failf "indexed cell into unstratified should compile: %s" e
  | Ok m ->
    Alcotest.(check (list (pair string string)))
      "one transfer, S_child -> V" [ ("S_child", "V") ] (transfer_pairs m "drain")

let test_transfer_into_a_staged_compartment_enters_stage_one () =
  (* A transfer from an unstaged compartment into a `via`-staged one lands in
     its first stage, as every inflow does. *)
  let src = {|
    time_unit = 'days
    compartments { S, V }
    parameters { cov : probability  omega : rate }
    transitions { waning : V --> S via erlang(stages = 3, rate = omega) }
    interventions { vacc : transfer(fraction = cov, from = S, to = V) at [1] }
    init { S = 100  V = 10 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  match Compiler.compile ~name:"staged_endpoint" src with
  | Error e -> Alcotest.failf "a transfer into a staged compartment should compile: %s" e
  | Ok m ->
    Alcotest.(check (list (pair string string)))
      "one transfer, S -> V_s1" [ ("S", "V_s1") ] (transfer_pairs m "vacc")

let test_event_bare_stratified_transfer_expands () =
  (* events {} shares the action resolver, so it must fan out identically. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, V }
    stratify(by = age)
    parameters { cov : probability }
    transitions {}
    events { leak : transfer(fraction = cov, from = S, to = V) at [1] }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  match Compiler.compile ~name:"event_transfer" src with
  | Error e -> Alcotest.failf "event bare stratified transfer should expand: %s" e
  | Ok m ->
    Alcotest.(check (list (pair string string)))
      "one paired transfer per stratum"
      [ ("S_child", "V_child"); ("S_adult", "V_adult") ]
      (transfer_pairs m "leak")

let test_bare_stratified_transfer_count_rejected () =
  (* `count` is an absolute quantity, so expanding it per stratum silently
     multiplies the total by the number of strata. The spec's §25.10 example
     covers `fraction` only; rather than guess, reject and make the modeller
     say which they meant. *)
  let src = strat_transfer_model
    "transfer(count = 10, from = S, to = V)" in
  compile_expect_error_code ~code:"E238" ~contains:"count" src

let test_unstratified_transfer_unchanged () =
  (* Positive control: the ordinary single-cell case must not regress. *)
  let src = {|
    time_unit = 'days
    compartments { S, V }
    parameters { cov : probability }
    transitions {}
    interventions {
      vacc : transfer(fraction = cov, from = S, to = V) at [1]
    }
    init { S = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  match Compiler.compile ~name:"flat_transfer" src with
  | Error e -> Alcotest.failf "unstratified transfer should compile: %s" e
  | Ok m ->
    Alcotest.(check (list (pair string string)))
      "exactly one transfer" [ ("S", "V") ] (transfer_pairs m "vacc")

let test_unstratified_transfer_count_still_allowed () =
  (* Positive control: `count` is only ambiguous when it would fan out. On a
     single cell it stays legal. *)
  let src = {|
    time_unit = 'days
    compartments { S, V }
    parameters { cov : probability }
    transitions {}
    interventions {
      vacc : transfer(count = 10, from = S, to = V) at [1]
    }
    init { S = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  match Compiler.compile ~name:"flat_transfer_count" src with
  | Error e -> Alcotest.failf "unstratified count transfer should compile: %s" e
  | Ok m ->
    Alcotest.(check (list (pair string string)))
      "exactly one transfer" [ ("S", "V") ] (transfer_pairs m "vacc")

let test_explicitly_indexed_transfer_unchanged () =
  (* Positive control: the workaround users write today — one indexed
     intervention per stratum — must keep working, and `count` stays legal
     there because each instance names a single cell. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, V }
    stratify(by = age)
    parameters { cov : probability }
    transitions {}
    interventions {
      vacc[a in age] : transfer(count = 10, from = S[a], to = V[a]) at [1]
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  match Compiler.compile ~name:"indexed_transfer" src with
  | Error e -> Alcotest.failf "indexed transfer should compile: %s" e
  | Ok m ->
    let all = List.concat_map (fun (i : Ir.intervention) ->
      List.filter_map (function
        | Ir.AbsoluteTransfer t -> Some (t.Ir.src, Option.value ~default:"" t.Ir.dst)
        | _ -> None) i.Ir.actions) m.Ir.interventions in
    Alcotest.(check (list (pair string string)))
      "one transfer per indexed instance"
      [ ("S_child", "V_child"); ("S_adult", "V_adult") ] all

let test_action_targets_valid_still_compile () =
  (* Positive control for both verbs: an expanded stratum name for `set`, a
     plain declared compartment for `add`. Neither may regress. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, I }
    stratify(by = age)
    parameters { x : rate }
    transitions {}
    interventions {
      zap  : { I_child = 0 at = [1] }
      seed : add(I_adult, 1) at [2]
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  match Compiler.compile ~name:"test_action_targets_ok" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let names = List.map (fun (iv : Ir.intervention) -> iv.Ir.name) m.Ir.interventions in
    Alcotest.(check bool) "zap emitted"  true (List.mem "zap" names);
    Alcotest.(check bool) "seed emitted" true (List.mem "seed" names)

let test_missing_transfer_from_single_diagnostic () =
  (* One root cause, one diagnostic. A transfer missing `from =` resolves its
     src to the "?" placeholder; the IR-level target check (E503) must not
     pile a second, more confusing error on top of the E261 that names the real
     mistake. *)
  let src = {|
    time_unit = 'days
    compartments { S, V }
    parameters { x : rate }
    transitions {}
    interventions {
      vacc : transfer(to = V, fraction = 0.5) at [1]
    }
    init { S = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"test_missing_from" src in
  Diagnostics.json_errors_mode := false;
  (match result with
   | Ok _ -> Alcotest.fail "expected E261 but compile succeeded"
   | Error e ->
     Alcotest.(check bool) "E261 present" true (contains_substring ~needle:"E261" e);
     Alcotest.(check bool) "no E503 pile-on" false (contains_substring ~needle:"E503" e))

let test_event_add_unknown_target_rejected () =
  (* Events share the action grammar, so they must share the validation. *)
  let src = {|
    time_unit = 'days
    compartments { S }
    parameters { x : rate }
    transitions {}
    events {
      seed : add(Z, 1) at [1]
    }
    init { S = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E265" ~contains:"Z" src

(* ── Recurring intervention block syntax ─────────────────────────────────
   transfer(...) { every = T, from = T0, to    = T1 } — exists alongside
   the existing at [t1, t2, ...] form. *)

let test_recurring_block_transfer () =
  let src = {|
    time_unit = 'days
    compartments { S, V }
    parameters { vacc_rate : probability in [0.0, 1.0] }
    transitions {}
    init { S = 1000  V = 0 }
    simulate { from = 0 'days  to = 365 'days }
    interventions {
      routine : transfer(fraction = vacc_rate, from = S, to = V) {
        every = 30 'days
        from  = 0 'days
        to    = 365 'days
      }
    }
  |} in
  match Compiler.compile ~name:"test_recurring" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let iv = List.hd m.Ir.interventions in
    (match iv.Ir.fire with
     | Ir.Scheduled (Ir.Recurring { start; period; end_; at_day = None }) ->
       Alcotest.(check (float 1e-9)) "start" 0.0 start;
       Alcotest.(check (float 1e-9)) "period = 30 days" 30.0 period;
       Alcotest.(check (float 1e-9)) "end" 365.0 end_
     | _ -> Alcotest.fail "expected Recurring schedule")

let test_recurring_kwargs_any_order () =
  (* to / from / every in arbitrary order — all should work. *)
  let src = {|
    time_unit = 'days
    compartments { S, V }
    transitions {}
    init { S = 1 }
    simulate { from = 0 'days  to = 100 'days }
    interventions {
      r : transfer(fraction = 0.1, from = S, to = V) {
        to    = 100 'days
        every = 7 'days
        from  = 14 'days
      }
    }
  |} in
  match Compiler.compile ~name:"test_order" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let iv = List.hd m.Ir.interventions in
    (match iv.Ir.fire with
     | Ir.Scheduled (Ir.Recurring { start; period; end_; _ }) ->
       Alcotest.(check (float 1e-9)) "start" 14.0 start;
       Alcotest.(check (float 1e-9)) "period" 7.0 period;
       Alcotest.(check (float 1e-9)) "end" 100.0 end_
     | _ -> Alcotest.fail "expected Recurring")

let test_recurring_unit_conversion () =
  (* Per-year interval with time_unit = weeks. *)
  let src = {|
    time_unit = 'weeks
    compartments { S, V }
    transitions {}
    init { S = 1 }
    simulate { from = 0 'weeks  to = 1 'years }
    interventions {
      r : transfer(fraction = 0.1, from = S, to = V) {
        every = 30 'days
        from  = 0 'days
        to    = 1 'years
      }
    }
  |} in
  match Compiler.compile ~name:"test_units" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let iv = List.hd m.Ir.interventions in
    (match iv.Ir.fire with
     | Ir.Scheduled (Ir.Recurring { period; end_; _ }) ->
       (* 30 days / 7 days/week = 30/7 weeks *)
       Alcotest.(check (float 1e-9)) "period in weeks" (30.0 /. 7.0) period;
       (* 1 year = 365.2425 days = 365.2425/7 weeks *)
       Alcotest.(check (float 1e-6)) "end in weeks" (365.2425 /. 7.0) end_
     | _ -> Alcotest.fail "expected Recurring")

let test_recurring_add_action () =
  (* Block syntax works with add() actions too, not just transfer(). *)
  let src = {|
    time_unit = 'days
    compartments { S }
    transitions {}
    init { S = 0 }
    simulate { from = 0 'days  to = 100 'days }
    events {
      influx : add(S, 50) {
        every = 10 'days
        from  = 0 'days
        to    = 100 'days
      }
    }
  |} in
  match Compiler.compile ~name:"test_add_recurring" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let iv = List.hd m.Ir.interventions in
    (match iv.Ir.fire with
     | Ir.Scheduled (Ir.Recurring { period; _ }) ->
       Alcotest.(check (float 1e-9)) "period" 10.0 period
     | _ -> Alcotest.fail "expected Recurring");
    (match List.hd iv.Ir.actions with
     | Ir.AddAction _ -> ()
     | _ -> Alcotest.fail "expected Add action")

let test_recurring_default_from_until () =
  (* 'from' and 'to' default to simulate.from / simulate.to when omitted.
     Only 'every' is required. *)
  let src = {|
    time_unit = 'days
    compartments { S, V }
    transitions {}
    init { S = 1 }
    simulate { from = 0 'days  to = 100 'days }
    interventions {
      r : transfer(fraction = 0.1, from = S, to = V) {
        every = 10 'days
      }
    }
  |} in
  match Compiler.compile ~name:"test_defaults" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let iv = List.hd m.Ir.interventions in
    (match iv.Ir.fire with
     | Ir.Scheduled (Ir.Recurring { start; period; end_; _ }) ->
       Alcotest.(check (float 1e-9)) "start defaults to t_start" 0.0 start;
       Alcotest.(check (float 1e-9)) "period"                     10.0 period;
       Alcotest.(check (float 1e-9)) "end defaults to t_end"     100.0 end_
     | _ -> Alcotest.fail "expected Recurring")

let test_recurring_at_times_still_works () =
  (* Regression guard: the existing at [...] form still compiles unchanged. *)
  let src = {|
    time_unit = 'days
    compartments { S, V }
    transitions {}
    init { S = 1 }
    simulate { from = 0 'days  to = 365 'days }
    interventions {
      pulses : transfer(fraction = 0.5, from = S, to = V) at [30, 60, 90]
    }
  |} in
  match Compiler.compile ~name:"regression" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    match (List.hd m.Ir.interventions).fire with
    | Ir.Scheduled (Ir.AtTimes ts) ->
      Alcotest.(check int) "three pulses" 3 (List.length ts)
    | _ -> Alcotest.fail "expected AtTimes"

let test_block_transition_missing_rate_e213 () =
  (* A block-form transition with no `rate = …`
     (and no inline `@ …`) must be a hard E213 error, not a silent zero-rate
     (never-firing) transition. The diagnostic must name the offending
     transition ("infection"), per "error messages are a feature". *)
  compile_expect_error_code ~code:"E213" ~contains:"infection" {|
    time_unit = 'days
    compartments { S, I }
    transitions {
      infection : S --> I { }
    }
    init { S = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |}

let test_recurring_e240_zero_every () =
  compile_expect_error_code ~code:"E240" ~contains:"'every' must be positive" {|
    time_unit = 'days
    compartments { S, V }
    transitions {}
    init { S = 1 }
    simulate { from = 0 'days  to = 10 'days }
    interventions {
      r : transfer(fraction = 0.1, from = S, to = V) {
        every = 0 'days
        from  = 0 'days
        to    = 10 'days
      }
    }
  |}

let test_recurring_e241_inverted_range () =
  compile_expect_error_code ~code:"E241" ~contains:"must be <= 'to'" {|
    time_unit = 'days
    compartments { S, V }
    transitions {}
    init { S = 1 }
    simulate { from = 0 'days  to = 10 'days }
    interventions {
      r : transfer(fraction = 0.1, from = S, to = V) {
        every = 1 'days
        from  = 20 'days
        to    = 10 'days
      }
    }
  |}

let test_recurring_e242_schedule_too_long () =
  (* 10 'days / 1e-6 'days = 1e7 firings → far over the cap. *)
  compile_expect_error_code ~code:"E242" ~contains:"cap" {|
    time_unit = 'days
    compartments { S, V }
    transitions {}
    init { S = 1 }
    simulate { from = 0 'days  to = 10 'years }
    interventions {
      r : transfer(fraction = 0.1, from = S, to = V) {
        every = 0.000001 'days
        from  = 0 'days
        to    = 10 'days
      }
    }
  |}

(* ── Scenario `extends` (single-inheritance sugar) ───────────────────────── *)

let find_scenario (m : Ir.model) name =
  List.find (fun (p : Ir.preset) -> p.preset_name = name) m.presets

let extends_boilerplate = {|
    time_unit = 'days
    compartments { S }
    parameters { x : rate }
    transitions {}
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |}

let test_extends_inherits_set_values () =
  let src = extends_boilerplate ^ {|
    scenarios {
      baseline { set = { x = 0.3 } }
      child    { extends = baseline }
    }
  |} in
  let m = compile_expect_ok src in
  let child = find_scenario m "child" in
  Alcotest.(check (float 1e-9)) "inherits x" 0.3 (List.assoc "x" child.preset_params)

let test_extends_child_overrides_key () =
  let src = extends_boilerplate ^ {|
    scenarios {
      baseline { set = { x = 0.3 } }
      hot      { extends = baseline   set = { x = 0.9 } }
    }
  |} in
  let m = compile_expect_ok src in
  let hot = find_scenario m "hot" in
  Alcotest.(check (float 1e-9)) "child overrides" 0.9 (List.assoc "x" hot.preset_params)

let test_extends_enable_append_dedup () =
  let src = {|
    time_unit = 'days
    compartments { S, V }
    parameters { x : rate }
    transitions {}
    init { S = 1 }
    simulate { from = 0 'days  to = 10 'days }
    interventions {
      a : transfer(fraction = 0.1, from = S, to = V) at [1]
      b : transfer(fraction = 0.1, from = S, to = V) at [2]
      c : transfer(fraction = 0.1, from = S, to = V) at [3]
    }
    scenarios {
      parent { enable = [a, b] }
      child  { extends = parent   enable = [b, c] }
    }
  |} in
  let m = compile_expect_ok src in
  let child = find_scenario m "child" in
  (* Parent-first, child-second, dedup: [a; b; c] *)
  Alcotest.(check (list string)) "enable append+dedup"
    ["a"; "b"; "c"] child.preset_enable

let test_extends_three_level_chain () =
  let src = extends_boilerplate ^ {|
    scenarios {
      a { set = { x = 0.1 } }
      b { extends = a  set = { x = x * 2 } }
      c { extends = b  set = { x = x * 3 } }
    }
  |} in
  let m = compile_expect_ok src in
  let c = find_scenario m "c" in
  (* 0.1 × 2 × 3 = 0.6 *)
  Alcotest.(check (float 1e-9)) "three-level chain" 0.6 (List.assoc "x" c.preset_params)

let test_extends_e353_cycle () =
  compile_expect_error_code ~code:"E353" ~contains:"cycle"
    (extends_boilerplate ^ {|
    scenarios {
      a { extends = b }
      b { extends = a }
    }
  |})

let test_extends_e354_unknown_with_suggestion () =
  compile_expect_error_code ~code:"E354" ~contains:"baseline"
    (extends_boilerplate ^ {|
    scenarios {
      foo { extends = baselime }
      baseline {}
    }
  |})

let test_extends_scale_interaction () =
  (* Parent sets, child scales the same key. Child's scale evaluated
     after parent's set is in scope — scale of 0.5 against parent's 0.4
     is what makes it to the scale preset field (scales are applied at
     simulate time as multipliers; resolution here is just value
     computation). *)
  let src = extends_boilerplate ^ {|
    scenarios {
      p { set = { x = 0.4 } }
      c { extends = p   scale = { x = 0.5 } }
    }
  |} in
  let m = compile_expect_ok src in
  let c = find_scenario m "c" in
  Alcotest.(check (float 1e-9)) "scale resolves" 0.5 (List.assoc "x" c.preset_scale);
  (* Child inherits parent's set too *)
  Alcotest.(check (float 1e-9)) "parent set flows through"
    0.4 (List.assoc "x" c.preset_params)

let test_extends_child_references_parent_value () =
  (* Regression: `x = x * 1.5` in child must see parent's x. *)
  let src = extends_boilerplate ^ {|
    scenarios {
      parent { set = { x = 0.4 } }
      warmer { extends = parent   set = { x = x * 1.5 } }
    }
  |} in
  let m = compile_expect_ok src in
  let w = find_scenario m "warmer" in
  Alcotest.(check (float 1e-9)) "parent-first resolution"
    0.6 (List.assoc "x" w.preset_params)

let test_extends_e355_depth_exceeds () =
  compile_expect_error_code ~code:"E355" ~contains:"chain"
    (extends_boilerplate ^ {|
    scenarios {
      s1 {}
      s2 { extends = s1 }
      s3 { extends = s2 }
      s4 { extends = s3 }
      s5 { extends = s4 }
      s6 { extends = s5 }
      s7 { extends = s6 }
    }
  |})

(* gh#115: scenario enable/disable/compose/set/scale names must be
   validated. *)

let scenario_validation_boilerplate = {|
    time_unit = 'days
    compartments { S, V }
    parameters { x : rate  cov : probability }
    transitions {}
    init { S = 1 }
    simulate { from = 0 'days  to = 10 'days }
    interventions {
      sia : transfer(fraction = cov, from = S, to = V) at [1]
    }
  |}

let test_scenario_enable_unknown_intervention_is_e267 () =
  compile_expect_error_code ~code:"E267" ~contains:"sai"
    (scenario_validation_boilerplate ^ {|
    scenarios {
      high_coverage { enable = [sai] }
    }
  |})

let test_scenario_disable_unknown_intervention_is_e267 () =
  compile_expect_error_code ~code:"E267" ~contains:"siaa"
    (scenario_validation_boilerplate ^ {|
    scenarios {
      baseline {}
      no_sia { extends = baseline   disable = [siaa] }
    }
  |})

let test_scenario_set_unknown_param_is_e268 () =
  compile_expect_error_code ~code:"E268" ~contains:"cvo"
    (scenario_validation_boilerplate ^ {|
    scenarios {
      typo_cov { set = { cvo = 0.9 } }
    }
  |})

let test_scenario_scale_unknown_param_is_e268 () =
  compile_expect_error_code ~code:"E268" ~contains:"xxx"
    (scenario_validation_boilerplate ^ {|
    scenarios {
      typo_scale { scale = { xxx = 2.0 } }
    }
  |})

let test_scenario_compose_unknown_scenario_is_e269 () =
  compile_expect_error_code ~code:"E269" ~contains:"missing"
    (scenario_validation_boilerplate ^ {|
    scenarios {
      base { set = { x = 0.3 } }
      composed { compose = [base, missing] }
    }
  |})

(* gh#1203: `enable = sia` without brackets used to enable nothing (any
   non-list was read as []), the same for `disable` and `compose`, and a
   non-name list member was dropped. Each is now E123 with the bracketed
   form in the hint. *)
let scenario_shape_src fields =
  scenario_validation_boilerplate ^ Printf.sprintf {|
    scenarios {
      base { set = { x = 0.3 } }
      arm { %s }
    }
  |} fields

let test_scenario_bare_enable_is_e123 () =
  compile_expect_error_code ~code:"E123" ~contains:"enable = [sia]"
    (scenario_shape_src "enable = sia")

let test_scenario_bare_disable_is_e123 () =
  compile_expect_error_code ~code:"E123" ~contains:"disable = [sia]"
    (scenario_shape_src "disable = sia")

let test_scenario_bare_compose_is_e123 () =
  compile_expect_error_code ~code:"E123" ~contains:"compose = [base]"
    (scenario_shape_src "compose = base")

let test_scenario_list_non_name_is_e123 () =
  compile_expect_error_code ~code:"E123" ~contains:"enable"
    (scenario_shape_src "enable = [sia, 3]")

(* The diagnostic is located on the line of the offending field. *)
let test_scenario_bare_enable_is_located () =
  let src = scenario_shape_src "enable = sia" in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile ~name:"test_err" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Ok _ -> Alcotest.fail "expected E123"
  | Error e ->
    let expected =
      let lines = String.split_on_char '\n' src in
      let rec find i = function
        | [] -> None
        | l :: rest -> if contains_substring ~needle:"enable = sia" l then Some i
                       else find (i + 1) rest in
      find 1 lines in
    Alcotest.(check (option int)) "E123 on the `enable` line"
      expected (line_of_code ~code:"E123" e)

(* gh#1203: `x = { y = 1 }` (a brace block under a key other than set/scale)
   used to set x to 0. Now E124, naming the accepted keys. *)
let test_scenario_unknown_block_key_is_e124 () =
  compile_expect_error_code ~code:"E124" ~contains:"set = { x = "
    (scenario_shape_src "x = { y = 1 }")

let test_scenario_bracketed_lists_still_compile () =
  ignore (compile_expect_ok
    (scenario_shape_src "enable = [sia]\n disable = []\n compose = [base]"))

let test_scenario_enable_known_intervention_compiles () =
  let _m = compile_expect_ok
    (scenario_validation_boilerplate ^ {|
    scenarios {
      high_coverage { enable = [sia] }
    }
  |}) in ()

(* `fitted` is the reserved name for
   the no-overlay row in the `scenario` column. A preset by that name would
   shadow the reserved value, so the compiler rejects it (E291) with a
   migration-style diagnostic. *)
let test_scenario_named_fitted_is_reserved_e291 () =
  compile_expect_error_code ~code:"E291" ~contains:"reserved"
    (scenario_validation_boilerplate ^ {|
    scenarios {
      fitted { set = { x = 0.3 } }
    }
  |})

(* gh#130: an indexed intervention `sia[reg in region]` expands to
   per-instance names (`sia_north`, `sia_south`). A scenario may enable
   a single expanded instance — the runtime filter
   (`resolve_enable_list`, rust/crates/cli/src/util.rs) accepts an exact
   instance name, so the E267 validator must too. Before the fix it knew
   only the family name `sia` and false-positived on `sia_north`. *)
let indexed_intervention_boilerplate = {|
    time_unit = 'days
    dimensions { region = [north, south] }
    compartments { S, V }
    stratify(by = region)
    parameters { x : rate  cov : probability }
    transitions {}
    init { S[reg in region] = 1 }
    simulate { from = 0 'days  to = 10 'days }
    interventions {
      sia[reg in region] : transfer(fraction = cov, from = S[reg], to = V[reg]) at [1]
    }
  |}

let test_scenario_enable_expanded_instance_compiles () =
  let _m = compile_expect_ok
    (indexed_intervention_boilerplate ^ {|
    scenarios {
      targeted_north { enable = [sia_north] }
    }
  |}) in ()

let test_scenario_disable_expanded_instance_compiles () =
  let _m = compile_expect_ok
    (indexed_intervention_boilerplate ^ {|
    scenarios {
      baseline {}
      drop_south { extends = baseline   disable = [sia_south] }
    }
  |}) in ()

(* Negative control: the union accepts only *real* expanded instances —
   a typo on an instance name (`sia_east`, no such region) still E267s,
   so the gh#130 fix did not silently widen the validator to accept any
   `sia_*`. *)
let test_scenario_enable_bogus_instance_still_e267 () =
  compile_expect_error_code ~code:"E267" ~contains:"sia_east"
    (indexed_intervention_boilerplate ^ {|
    scenarios {
      typo { enable = [sia_east] }
    }
  |})

let test_extends_w310_on_enable_dedup () =
  (* Compile should succeed but emit a W310 warning naming the parent
     and showing the resolved enable list. *)
  let src = {|
    time_unit = 'days
    compartments { S, V }
    parameters { x : rate }
    transitions {}
    init { S = 1 }
    simulate { from = 0 'days  to = 10 'days }
    interventions {
      a : transfer(fraction = 0.1, from = S, to = V) at [1]
      b : transfer(fraction = 0.1, from = S, to = V) at [2]
    }
    scenarios {
      p { enable = [a] }
      c { extends = p   enable = [b] }
    }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"w310_test" src in
  Diagnostics.json_errors_mode := false;
  (* Inspect ctx.diags to assert the warning fired, not only that the enable
     list merged. *)
  match r with
  | Error e -> Alcotest.failf "should compile despite W310: %s" e
  | Ok d ->
    let c = find_scenario d.model "c" in
    Alcotest.(check (list string)) "merged enable" ["a"; "b"] c.preset_enable;
    let has_w310 =
      List.exists (fun (diag : Diagnostics.diagnostic) ->
        diag.code = "W310" && diag.severity = Diagnostics.Warning
      ) d.ctx.diags.diags
    in
    Alcotest.(check bool) "W310 warning was emitted" true has_w310

(* ── L401: Euler-correction with fixed time literal (gh#54) ────────────────── *)

let count_diags_with_code (diags : Diagnostics.diagnostic list) code =
  List.length (List.filter (fun (d : Diagnostics.diagnostic) -> d.code = code) diags)

let test_l401_fires_on_fixed_time_literal () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters {
      R0    : rate  in [0.1, 5.0]
      gamma : rate  in [0.1, 1.0]
    }
    transitions {
      bad : S --> I @ R0 * (1 - exp(-(gamma) * 1 'days)) * S
      ok  : I --> S @ gamma * I
    }
    init { S = 100 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"l401_test" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "should compile despite L401: %s" e
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "L401" in
    Alcotest.(check int) "L401 fires once on the bad transition" 1 n

let test_l401_no_fire_when_dt_used () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters {
      R0    : rate  in [0.1, 5.0]
      gamma : rate  in [0.1, 1.0]
    }
    transitions {
      good : I --> S @ (1 - exp(-gamma * dt)) / dt * I
    }
    init { I = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"l401_dt_test" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "should compile cleanly: %s" e
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "L401" in
    Alcotest.(check int) "no L401 when dt is used" 0 n;
    (* Confirm the parse + expansion produced an actual Ir.Dt node. *)
    let rec contains_dt = function
      | Ir.Dt -> true
      | Ir.BinOp { left; right; _ } -> contains_dt left || contains_dt right
      | Ir.UnOp { arg; _ } -> contains_dt arg
      | Ir.Cond { pred; then_; else_ } ->
        contains_dt pred || contains_dt then_ || contains_dt else_
      | Ir.UncheckedDim u -> contains_dt u.inner
      | Ir.TableLookup (_, args) -> List.exists contains_dt args
      | Ir.Reduce terms -> List.exists contains_dt terms
      | Ir.BindingRef _ -> false
      | Ir.PerEvalRef _ -> false
      | Ir.Const _ | Ir.UnitLiteral _ | Ir.Param _ | Ir.ConstRef _ | Ir.Pop _ | Ir.PopSum _ | Ir.ObsAnchor _
      | Ir.Time | Ir.Projected | Ir.ObsColumnRef _ | Ir.ObsFlowRef _ | Ir.TimeFunc _ | Ir.ForcingBasis _ -> false
    in
    let any_tr_uses_dt = List.exists (fun (t : Ir.transition) ->
      contains_dt t.rate
    ) d.model.transitions in
    Alcotest.(check bool) "Ir.Dt appears in expanded rate" true any_tr_uses_dt;
    (* Round-trip through serde: serialize, parse back, structural equality. *)
    let json   = Serde.model_to_json d.model in
    let model' = Serde.model_of_json json in
    Alcotest.(check bool) "model survives serde round-trip"
      true (d.model = model')

let test_l401_no_fire_on_unit_conversion () =
  (* Pure unit conversion without exp() — must not fire. *)
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters {
      mu    : rate  in [0.001, 1.0]
      gamma : rate  in [0.1, 1.0]
    }
    let mu_per_day = mu / 1 'days
    transitions {
      good : I --> S @ gamma * I
    }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"l401_unit_test" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error _ -> ()  (* compile may fail for other reasons; we only care L401 wasn't tripped if it did succeed *)
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "L401" in
    Alcotest.(check int) "no L401 on unit conversion (no exp)" 0 n

(* ── L403: manual re-conversion of an already-rescaled rate forcing (gh#13) ── *)

(* True iff some L403 diagnostic's message contains [needle]. *)
let l403_msg_contains needle (diags : Diagnostics.diagnostic list) =
  List.exists (fun (d : Diagnostics.diagnostic) ->
    d.code = "L403" && contains_substring ~needle d.message
  ) diags

(* Div form: `birthrate(t) * popsize(t) / 365.25`. birthrate is 'per_year (a
   rate forcing, already rescaled at load); popsize is 'count. L403 must fire
   once, naming the forcing and the magnitude. *)
let test_l403_fires_on_div_conversion () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { R0 : rate in [0.1, 5.0] }
    forcing {
      birthrate : interpolated 'per_year { times = [0, 100]  values = [0.02, 0.03]  method = linear }
      popsize   : interpolated 'count    { times = [0, 100]  values = [1000, 1100]  method = linear }
    }
    transitions {
      births : S --> I @ birthrate(t) * popsize(t) / 365.25
    }
    init { S = 100 }
    simulate { from = 0 'days  to = 100 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"l403_div" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "should compile despite L403: %s" e
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "L403" in
    Alcotest.(check int) "L403 fires once on the div-conversion" 1 n;
    Alcotest.(check bool) "L403 names the forcing" true
      (l403_msg_contains "birthrate" d.ctx.diags.diags);
    Alcotest.(check bool) "L403 names the magnitude" true
      (l403_msg_contains "365.25" d.ctx.diags.diags)

(* Reciprocal-as-Mul form: `birthrate(t) * (1 / 365.25) * S`. The lint runs
   pre-constant-fold, so `1 / 365.25` is `Div{Const 1, Const 365.25}`. *)
let test_l403_fires_on_reciprocal_mul () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { R0 : rate in [0.1, 5.0] }
    forcing {
      birthrate : interpolated 'per_year { times = [0, 100]  values = [0.02, 0.03]  method = linear }
    }
    transitions {
      births : S --> I @ birthrate(t) * (1 / 365.25) * S
    }
    init { S = 100 }
    simulate { from = 0 'days  to = 100 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"l403_recip" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "should compile despite L403: %s" e
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "L403" in
    Alcotest.(check int) "L403 fires once on the reciprocal-mul" 1 n;
    Alcotest.(check bool) "L403 names the forcing" true
      (l403_msg_contains "birthrate" d.ctx.diags.diags)

(* Control: plain use `birthrate(t) * S` — no bare conversion → no L403. *)
let test_l403_no_fire_on_plain_use () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { R0 : rate in [0.1, 5.0] }
    forcing {
      birthrate : interpolated 'per_year { times = [0, 100]  values = [0.02, 0.03]  method = linear }
    }
    transitions {
      births : S --> I @ birthrate(t) * S
    }
    init { S = 100 }
    simulate { from = 0 'days  to = 100 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"l403_plain" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "should compile cleanly: %s" e
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "L403" in
    Alcotest.(check int) "no L403 on plain forcing use" 0 n

(* Control: a 'ratio and a 'count forcing divided by a conversion constant.
   Neither is a rate forcing, so the double-conversion bug does not apply. *)
let test_l403_no_fire_on_non_rate_forcing () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { R0 : rate in [0.1, 5.0] }
    forcing {
      seasonal : interpolated 'ratio { times = [0, 100]  values = [1.0, 1.2]  method = linear }
      popsize  : interpolated 'count { times = [0, 100]  values = [1000, 1100]  method = linear }
    }
    transitions {
      a : S --> I @ seasonal(t) / 365.25 * R0 * S
      b : S --> I @ popsize(t) / 365.25 * R0
    }
    init { S = 100 }
    simulate { from = 0 'days  to = 100 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"l403_nonrate" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "should compile cleanly: %s" e
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "L403" in
    Alcotest.(check int) "no L403 on 'ratio / 'count forcing" 0 n

(* ── gh#345: indexed (per-stratum) file-backed forcing ──────────────────────
   `cforce[p in patch] : interpolated { data=… key_col=patch … }` must expand to
   one interpolated forcing per patch, each carrying that patch's rows from the
   long-format file. Regression guard for the silent key-lookup bug: the filter
   level was looked up by the data-column name in an env keyed by the *binder*
   variable, so `[p in patch]` produced empty knots (interpolate-to-0 every-
   where, the gh#308 failure mode) unless the binder happened to be named
   `patch`. The stratum level comes from the binding, decoupled from both
   the binder name and the column name. ──────────────────────────────────────*)
let test_gh345_indexed_file_backed_forcing () =
  let dir = Filename.get_temp_dir_name () in
  let tsv = Filename.concat dir "camdl_gh345_temps.tsv" in
  let oc  = open_out tsv in
  output_string oc
    "patch\tweek\tcval\n\
     north\t0\t1.0\nnorth\t10\t2.0\nnorth\t20\t1.5\n\
     south\t0\t0.5\nsouth\t10\t0.8\nsouth\t20\t0.6\n";
  close_out oc;
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { patch = [north, south] }
    stratify(by = patch)
    let N[p in patch] = S[p] + I[p]
    parameters { beta : rate  gamma : rate }
    forcing {
      cforce[p in patch] : interpolated 'ratio {
        data = "camdl_gh345_temps.tsv"
        key_col = "patch"  time_col = "week"  value_col = "cval"  method = linear
      }
    }
    transitions {
      infection[p in patch] : S[p] --> I[p] @ beta * cforce[p] * S[p] * I[p] / N[p]
      recovery[p in patch]  : I[p] --> S[p] @ gamma * I[p]
    }
    init { S[north] = 990  I[north] = 10  S[south] = 495  I[south] = 5 }
    simulate { from = 0 'days  to = 20 'days }
  |} in
  let model_path = Filename.concat dir "camdl_gh345_model.camdl" in
  let m = match Compiler.compile ~name:"gh345" ~filename:model_path src with
    | Ok m    -> m
    | Error e -> Alcotest.failf "compile failed: %s" e
  in
  let values name =
    match List.find_opt (fun (tf : Ir.time_function) -> tf.name = name) m.time_functions with
    | Some { kind = Ir.Interpolated { source = Ir.Knots i; _ }; _ } ->
      List.map (function Ir.Const f -> f
                       | _ -> Alcotest.failf "%s: non-const knot" name) i.values
    | Some _ -> Alcotest.failf "%s is not an interpolated forcing" name
    | None   -> Alcotest.failf "forcing %s not found (got: [%s])" name
                  (String.concat ", "
                     (List.map (fun (t : Ir.time_function) -> t.name) m.time_functions))
  in
  Alcotest.(check (list (float 1e-9)))
    "north forcing gets north's own rows" [1.0; 2.0; 1.5] (values "cforce_north");
  Alcotest.(check (list (float 1e-9)))
    "south forcing gets south's own rows" [0.5; 0.8; 0.6] (values "cforce_south")

(* An external forcing, `data = external("NAME")`, is the run-time
   counterpart of `data = "path"`: no file is opened when the model compiles,
   and the forcing records what the runtime must read — the name a binding
   supplies a file under, the two columns, an indexed forcing's own stratum
   filter, and the factor that converts its declared unit to model time
   ('per_week under 'days is 1/7, 'ratio is 1). *)
let test_external_forcing_records_what_to_read () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { patch = [north, south] }
    stratify(by = patch)
    let N[p in patch] = S[p] + I[p]
    parameters { beta : rate  gamma : rate }
    forcing {
      school : interpolated 'ratio {
        data = external("school")  time_col = "date"  value_col = "in_term"  method = constant
      }
      imp[p in patch] : interpolated 'per_week {
        data = external("imp")  key_col = "patch"  time_col = "t"  value_col = "v"
      }
    }
    transitions {
      infection[p in patch] : S[p] --> I[p] @ (beta * school * I[p] / N[p] + imp[p]) * S[p]
      recovery[p in patch]  : I[p] --> S[p] @ gamma * I[p]
    }
    init { S[north] = 990  I[north] = 10  S[south] = 495  I[south] = 5 }
    simulate { from = 0 'days  to = 20 'days }
  |} in
  let m = match Compiler.compile ~name:"ext" ~filename:"ext.camdl" src with
    | Ok m    -> m
    | Error e -> Alcotest.failf "compile failed: %s" e
  in
  let series name =
    match List.find_opt (fun (tf : Ir.time_function) -> tf.name = name) m.time_functions with
    | Some { kind = Ir.Interpolated { source = Ir.External_series e; method_ }; data_source; _ } ->
      Alcotest.(check bool) (name ^ ": no compile-time file provenance") true (data_source = None);
      (e, method_)
    | Some _ -> Alcotest.failf "%s is not an external interpolated forcing" name
    | None   -> Alcotest.failf "forcing %s not found" name
  in
  let (school, school_method) = series "school" in
  Alcotest.(check string) "school: name" "school" school.name;
  Alcotest.(check string) "school: time column" "date" school.time_col;
  Alcotest.(check string) "school: value column" "in_term" school.value_col;
  Alcotest.(check bool) "school: no index, reads every row" true (school.key = None);
  Alcotest.(check (float 0.0)) "school: 'ratio is not scaled" 1.0 school.value_scale;
  Alcotest.(check string) "school: method" "constant" school_method;
  List.iter (fun level ->
    let (imp, _) = series ("imp_" ^ level) in
    Alcotest.(check string) ("imp_" ^ level ^ ": name") "imp" imp.name;
    (match imp.key with
     | Some { column; level = l } ->
       Alcotest.(check string) ("imp_" ^ level ^ ": key column") "patch" column;
       Alcotest.(check string) ("imp_" ^ level ^ ": its own level") level l
     | None -> Alcotest.failf "imp_%s: an indexed forcing must filter its rows" level);
    Alcotest.(check (float 1e-15)) ("imp_" ^ level ^ ": 'per_week under 'days")
      (1.0 /. 7.0) imp.value_scale)
    ["north"; "south"]

(* ── gh#345 sibling: the table-backed form ──────────────────────────────────
   The per-stratum series comes from a `tables {}` matrix, not a `data =` file.
   `table = temp_data` names the source, `time_dim = climate_week` names the
   time axis, and the forcing's `[p in patch]` index binds the stratum — no `:`
   slice, no inference. The `climate_week` levels here arrive out of numeric
   order (10, 0, 20 by first occurrence), so this also pins that the knots are
   sorted by time (each value paired to its own time). ───────────────────────*)
let test_gh345_table_backed_forcing () =
  let dir = Filename.get_temp_dir_name () in
  let tsv = Filename.concat dir "camdl_gh345t.tsv" in
  let oc  = open_out tsv in
  (* week first-occurrence order is 10, 0, 20 — deliberately unsorted *)
  output_string oc
    "patch\tweek\ttemp_data\n\
     north\t10\t2.0\nnorth\t0\t1.0\nnorth\t20\t1.5\n\
     south\t10\t0.8\nsouth\t0\t0.5\nsouth\t20\t0.6\n";
  close_out oc;
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions {
      patch        = [north, south]
      climate_week = read("camdl_gh345t.tsv", column = "week")
    }
    stratify(by = patch)
    let N[p in patch] = S[p] + I[p]
    parameters { beta : rate  gamma : rate }
    tables {
      temp_data[patch, week: climate_week] : real 'ratio = read("camdl_gh345t.tsv")
    }
    forcing {
      cforce[p in patch] : interpolated 'ratio {
        table    = temp_data
        time_dim = climate_week
        method   = linear
      }
    }
    transitions {
      infection[p in patch] : S[p] --> I[p] @ beta * cforce[p] * S[p] * I[p] / N[p]
      recovery[p in patch]  : I[p] --> S[p] @ gamma * I[p]
    }
    init { S[north] = 990  I[north] = 10  S[south] = 495  I[south] = 5 }
    simulate { from = 0 'days  to = 20 'days }
  |} in
  let model_path = Filename.concat dir "camdl_gh345t_model.camdl" in
  let m = match Compiler.compile ~name:"gh345t" ~filename:model_path src with
    | Ok m    -> m
    | Error e -> Alcotest.failf "compile failed: %s" e
  in
  let interp name =
    match List.find_opt (fun (tf : Ir.time_function) -> tf.name = name) m.time_functions with
    | Some { kind = Ir.Interpolated { source = Ir.Knots i; _ }; _ } ->
      let consts = List.map (function Ir.Const x -> x
                                    | _ -> Alcotest.failf "%s: non-const knot" name) in
      (consts i.times, consts i.values)
    | Some _ -> Alcotest.failf "%s is not an interpolated forcing" name
    | None   -> Alcotest.failf "forcing %s not found" name
  in
  let (north_t, north_v) = interp "cforce_north" in
  let (_south_t, south_v) = interp "cforce_south" in
  (* knots sorted by time despite the unsorted dimension levels *)
  Alcotest.(check (list (float 1e-9)))
    "times sorted to the climate_week levels" [0.0; 10.0; 20.0] north_t;
  Alcotest.(check (list (float 1e-9)))
    "north = row `north`, value paired to its own time" [1.0; 2.0; 1.5] north_v;
  Alcotest.(check (list (float 1e-9)))
    "south = row `south`, value paired to its own time" [0.5; 0.8; 0.6] south_v

(* gh#345: a table dimension neither indexed by the forcing nor named as
   time_dim is a named error (E229) — never a silent axis guess. *)
let test_gh345_table_unaccounted_dim_rejected () =
  let dir = Filename.get_temp_dir_name () in
  let tsv = Filename.concat dir "camdl_gh345u.tsv" in
  let oc  = open_out tsv in
  output_string oc
    "patch\tseason\tweek\tclim\n\
     north\twet\t0\t1.0\nnorth\twet\t10\t2.0\n\
     north\tdry\t0\t1.1\nnorth\tdry\t10\t2.1\n\
     south\twet\t0\t0.5\nsouth\twet\t10\t0.8\n\
     south\tdry\t0\t0.6\nsouth\tdry\t10\t0.9\n";
  close_out oc;
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions {
      patch  = [north, south]
      season = [wet, dry]
      week   = read("camdl_gh345u.tsv", column = "week")
    }
    stratify(by = patch)
    let N[p in patch] = S[p] + I[p]
    parameters { beta : rate  gamma : rate }
    tables {
      clim[patch, season, week] : real 'ratio = read("camdl_gh345u.tsv")
    }
    forcing {
      cforce[p in patch] : interpolated 'ratio {
        table    = clim
        time_dim = week
        method   = linear
      }
    }
    transitions {
      infection[p in patch] : S[p] --> I[p] @ beta * cforce[p] * S[p] * I[p] / N[p]
      recovery[p in patch]  : I[p] --> S[p] @ gamma * I[p]
    }
    init { S[north] = 990  I[north] = 10  S[south] = 495  I[south] = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile ~name:"gh345u" ~filename:(Filename.concat dir "m.camdl") src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Ok _    -> Alcotest.failf "expected E229 for the unaccounted `season` dimension"
  | Error e ->
    if not (contains_substring ~needle:"E229" e) then
      Alcotest.failf "expected error code E229, got: %s" e;
    if not (contains_substring ~needle:"season" e) then
      Alcotest.failf "error must name the unaccounted `season` dimension, got: %s" e

(* A table-backed forcing indexed twice over the same dimension (a
   time-varying contact matrix, `W[a in age, b in age]` over `age × age × yr`)
   must map the table's axes to the binders by position. Keying the lookup by
   dimension name gave both age axes the first binder's level, so every cell
   W[i, j] silently read the diagonal W[i, i]. Each cell's value here encodes
   its own indices (100·i + 10·j + year), so any mis-mapping is visible. *)
let repeated_dim_src ~binders = Printf.sprintf {|
    time_unit = 'years
    compartments { S, I }
    dimensions {
      age = [g0, g1, g2]
      yr  = read("camdl_tbl_rep.tsv", column = "yr")
    }
    stratify(by = age)
    parameters { beta : rate }
    tables { W_data[a: age, b: age, yr] : real 'ratio = read("camdl_tbl_rep.tsv") }
    forcing {
      W[%s] : interpolated 'ratio { table = W_data  time_dim = yr  method = constant }
    }
    let N[a in age] = S[a] + I[a]
    transitions {
      infect[a in age] : S[a] --> I[a] @ beta * S[a] * I[a] / N[a]
    }
    init { S[a in age] = 99  I[a in age] = 1 }
  |} binders

let write_repeated_dim_tsv dir =
  let oc = open_out (Filename.concat dir "camdl_tbl_rep.tsv") in
  output_string oc "a\tb\tyr\tW_data\n";
  for i = 0 to 2 do for j = 0 to 2 do for y = 0 to 1 do
    Printf.fprintf oc "g%d\tg%d\t%d\t%d\n" i j y (100 * i + 10 * j + y)
  done done done;
  close_out oc

let test_table_forcing_repeated_dim_positional () =
  let dir = Filename.get_temp_dir_name () in
  write_repeated_dim_tsv dir;
  let src = repeated_dim_src ~binders:"a in age, b in age" in
  let m = match Compiler.compile ~name:"tblrep" ~filename:(Filename.concat dir "m.camdl") src with
    | Ok m    -> m
    | Error e -> Alcotest.failf "compile failed: %s" e
  in
  for i = 0 to 2 do for j = 0 to 2 do
    let name = Printf.sprintf "W_g%d_g%d" i j in
    match List.find_opt (fun (tf : Ir.time_function) -> tf.name = name) m.time_functions with
    | Some { kind = Ir.Interpolated { source = Ir.Knots it; _ }; _ } ->
      let v = List.map (function Ir.Const x -> x | _ -> Alcotest.failf "%s: non-const knot" name) it.values in
      let base = float_of_int (100 * i + 10 * j) in
      Alcotest.(check (list (float 1e-9))) (name ^ " = W_data[i, j, ·]") [base; base +. 1.0] v
    | _ -> Alcotest.failf "interpolated forcing %s not found" name
  done done

(* The same keying let one binder over `age` stand for two `age` axes: the
   set-based accounting saw `age` covered and the lookup read the diagonal.
   Each non-time table axis needs its own binder; one short is E229. *)
let test_table_forcing_repeated_dim_underindexed_rejected () =
  let dir = Filename.get_temp_dir_name () in
  write_repeated_dim_tsv dir;
  let src = repeated_dim_src ~binders:"a in age" in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile ~name:"tblrep1" ~filename:(Filename.concat dir "m.camdl") src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Ok _    -> Alcotest.failf "expected E229: one `age` binder for a table with two `age` axes"
  | Error e ->
    if not (contains_substring ~needle:"E229" e) then
      Alcotest.failf "expected error code E229, got: %s" e

(* Control: `mu * S / 365.25` — a bare conversion constant, but no rate forcing
   anywhere in the numerator. Must not fire. *)
let test_l403_no_fire_on_unrelated_div () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters {
      R0 : rate in [0.1, 5.0]
      mu : rate in [0.001, 1.0]
    }
    forcing {
      birthrate : interpolated 'per_year { times = [0, 100]  values = [0.02, 0.03]  method = linear }
    }
    transitions {
      decay : I --> S @ mu * S / 365.25
    }
    init { S = 100 }
    simulate { from = 0 'days  to = 100 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"l403_unrel" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "should compile cleanly: %s" e
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "L403" in
    Alcotest.(check int) "no L403 without a rate forcing in the numerator" 0 n

(* The `let flow = birthrate(t) * popsize(t) / 365.25` idiom hoists into a
   model-level binding; the lint must walk binding bodies too, else this common
   pattern escapes it silently. *)
let test_l403_fires_via_hoisted_binding () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { R0 : rate in [0.1, 5.0] }
    forcing {
      birthrate : interpolated 'per_year { times = [0, 100]  values = [0.02, 0.03]  method = linear }
      popsize   : interpolated 'count    { times = [0, 100]  values = [1000, 1100]  method = linear }
    }
    let birth_flow = birthrate(t) * popsize(t) / 365.25
    transitions {
      births : S --> I @ birth_flow
    }
    init { S = 100 }
    simulate { from = 0 'days  to = 100 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"l403_hoist" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "should compile despite L403: %s" e
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "L403" in
    Alcotest.(check int) "L403 fires once via the hoisted binding" 1 n;
    Alcotest.(check bool) "L403 names the binding" true
      (l403_msg_contains "birth_flow" d.ctx.diags.diags)

(* gh#13, false positive: a `'per_day` forcing under `time_unit = 'days` is
   not rescaled at load (scale = 1.0), so dividing it by a constant is not a
   double conversion — there was no first conversion. 60 is a calendar
   constant that a generic magnitude set would match. L403 matches only the
   forcing's own magnitude (1/scale), and a same-unit forcing (scale = 1) is
   excluded, so this must not fire. *)
let test_l403_no_fire_on_same_unit_forcing () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { R0 : rate in [0.1, 5.0] }
    forcing {
      rate_pd : interpolated 'per_day { times = [0, 100]  values = [0.02, 0.03]  method = linear }
    }
    transitions {
      x : S --> I @ rate_pd(t) * S / 60
    }
    init { S = 100 }
    simulate { from = 0 'days  to = 100 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"l403_same_unit" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "should compile cleanly: %s" e
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "L403" in
    Alcotest.(check int) "no L403 on a same-unit (unrescaled) rate forcing" 0 n

(* gh#13, false positive: a `'per_year` forcing is rescaled under
   `time_unit = 'days` (scale = 1/365.2425, magnitude ≈ 365.2425), but here the
   divisor 12 is structural (12 provinces), not months. A generic magnitude set
   would match 12 (months/year); this forcing's own magnitude is ≈ 365.2425, so
   L403 must not fire. *)
let test_l403_no_fire_on_structural_divisor () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { R0 : rate in [0.1, 5.0] }
    forcing {
      import_rate : interpolated 'per_year { times = [0, 100]  values = [0.02, 0.03]  method = linear }
    }
    transitions {
      imp : S --> I @ import_rate(t) * S / 12
    }
    init { S = 100 }
    simulate { from = 0 'days  to = 100 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"l403_structural_div" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "should compile cleanly: %s" e
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "L403" in
    Alcotest.(check int) "no L403 when the divisor is not this forcing's magnitude" 0 n

(* ── gh#58: trig primitives (sin/cos/tanh) + pi/e ──────────────────────────── *)

let test_trig_pi_resolves_to_const () =
  (* `pi` in a rate expression resolves to Ir.Const 3.14159... *)
  let src = {|
    time_unit = 'days
    compartments { S }
    parameters { gamma : rate  in [0.001, 1.0] }
    let period = 1 'days
    transitions { dummy : S --> @ gamma * cos(2 * pi * t / period) }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"trig_pi_test" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "should compile: %s" e
  | Ok d ->
    let rec find_pi_const = function
      | Ir.Const c | Ir.UnitLiteral { value = c; _ }
        when Float.abs (c -. Float.pi) < 1e-9 -> true
      | Ir.BinOp { left; right; _ } -> find_pi_const left || find_pi_const right
      | Ir.UnOp { arg; _ } -> find_pi_const arg
      | Ir.Cond { pred; then_; else_ } ->
        find_pi_const pred || find_pi_const then_ || find_pi_const else_
      | Ir.UncheckedDim u -> find_pi_const u.inner
      | _ -> false
    in
    let any_tr_has_pi = List.exists (fun (t : Ir.transition) ->
      find_pi_const t.rate
    ) d.model.transitions in
    Alcotest.(check bool) "pi appears as Const ≈ π in the rate IR"
      true any_tr_has_pi

let test_trig_cos_compiles_and_dimchecks () =
  (* cos(dimensionless) → OK; rate compiles. *)
  let src = {|
    time_unit = 'days
    compartments { S }
    parameters {
      gamma : rate  in [0.001, 1.0]
      a1    : rate  in [0.001, 1.0]
    }
    let period = 1 'days
    transitions { dummy : S --> @ gamma * (1 + sin(2 * pi * t / period) + cos(2 * pi * t / period)) }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"trig_cos_test" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "cos(2π·t/period) should compile: %s" e
  | Ok _ -> ()

let test_trig_cos_rejects_dimensional_arg () =
  (* cos(t) where t : time → Dimcheck.Error (argument must be dimensionless). *)
  let src = {|
    time_unit = 'days
    compartments { S }
    parameters { gamma : rate  in [0.001, 1.0] }
    transitions { dummy : S --> @ gamma * cos(t) }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"trig_dim_test" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Ok d ->
    let dc = Dimcheck.check_model d.model in
    let n = List.length (List.filter (fun (x : Dimcheck.diagnostic) ->
      x.code = "E301" && x.severity = Dimcheck.Error
    ) dc.diagnostics) in
    Alcotest.(check bool) "E301 fired on cos(t)" true (n > 0)
  | Error _ -> ()  (* compile may have failed for other reasons *)

let test_trig_autodiff_matches_finite_diff () =
  (* Synthetic IR rate = b * sin(c), with c a literal constant.
     ∂/∂b of (b * sin(c)) = sin(c), a constant.
     Verify Autodiff.differentiate_rate emits exactly that. *)
  let c = Float.pi /. 4.0 in
  let rate = Ir.BinOp { op = Ir.Mul;
                        left  = Ir.Param "b";
                        right = Ir.UnOp { op = Ir.Sin; arg = Ir.Const c } } in
  let grads = match Autodiff.differentiate_rate rate ["b"] [] [] with
    | Ok g -> g
    | Error msg -> Alcotest.failf "differentiate_rate errored: %s" msg in
  match List.assoc_opt "b" grads with
  | None -> Alcotest.failf "no rate_grad for parameter 'b'"
  (* After simplify_fixpoint, the derivative folds to Const (sin c). *)
  | Some (Ir.DEGrad (Ir.Const v)) ->
    Alcotest.(check (float 1e-12))
      "∂(b*sin(c))/∂b = sin(c)" (sin c) v
  | Some _ -> Alcotest.failf "expected DEGrad (Const), got a non-constant or refused derivative"

(* ── Mean-field hoisting: a param-free aggregate-of-an-aggregate is shared ── *)

(* Two-scale coupling, the shape every metapopulation mean-field model has: a
   per-stratum total `N[h]`, a global total `N_glob` summing it, and a force of
   infection mixing a within-stratum and a between-stratum term. *)
let meanfield_src = {|
time_unit = 'days
compartments { S, I }
dimensions { hh = [h0, h1, h2] }
stratify(by = hh)
parameters {
  beta_w : rate in [0.0, 1.0]
  beta_b : rate in [0.0, 1.0]
  gamma  : rate in [0.0, 1.0]
}
let N[h in hh] = S[h] + I[h]
let I_glob = sum(h in hh, I[h])
let N_glob = sum(h in hh, N[h])
let foi[h in hh] = beta_w * I[h] / N[h] + beta_b * I_glob / N_glob
transitions {
  infection[h in hh] : S[h] --> I[h] @ foi[h] * S[h]
  recovery[h in hh]  : I[h] --> @ gamma * I[h]
}
init { S[h in hh] = 10.0
       I[h in hh] = 1.0 }
simulate { from = 0 'days
           to   = 10 'days }
|}

let binding_names (m : Ir.model) = List.map (fun (b : Ir.binding) -> b.Ir.bname) m.bindings

let test_meanfield_global_sum_is_hoisted () =
  (* `N_glob = sum(h in hh, N[h])` is param-free — its only leaves are
     compartments, reached through the param-free let `N`. It must hoist into
     model.bindings and be referenced once, not inlined as an O(H) sum into each
     of the H rates (and each of their gradients): that is the O(H²) blowup on a
     dense mean-field coupling. *)
  let m = compile_expect_ok meanfield_src in
  let names = binding_names m in
  List.iter (fun want ->
    if not (List.mem want names) then
      Alcotest.failf "'%s' is param-free and must hoist into model.bindings; got [%s]"
        want (String.concat "; " names))
    [ "N_glob"; "I_glob"; "N_h0"; "N_h1"; "N_h2" ];
  (* The use site references the binding rather than re-inlining the sum. *)
  let rec mentions_binding name (e : Ir.expr) = match e with
    | Ir.BindingRef n -> n = name
    | Ir.BinOp b -> mentions_binding name b.left || mentions_binding name b.right
    | Ir.UnOp u  -> mentions_binding name u.arg
    | Ir.Cond c  -> mentions_binding name c.pred || mentions_binding name c.then_
                    || mentions_binding name c.else_
    | Ir.Reduce ts -> List.exists (mentions_binding name) ts
    | Ir.UncheckedDim u -> mentions_binding name u.inner
    | _ -> false
  in
  let inf = List.find (fun (t : Ir.transition) -> t.name = "infection_h0") m.transitions in
  Alcotest.(check bool) "infection_h0's rate references the shared N_glob binding"
    true (mentions_binding "N_glob" inf.rate)

let test_param_bearing_let_still_refuses_to_hoist () =
  (* The contract the recursion must not break (validate.ml's ParamInBinding):
     [autodiff] differentiates BindingRef to 0 under WrtParam, so a hoisted body
     that reaches a Param would silently zero that parameter's gradient. `foi[h]`
     reaches beta_w/beta_b, so it must stay inlined. *)
  let m = compile_expect_ok meanfield_src in
  let names = binding_names m in
  List.iter (fun (b : Ir.binding) ->
    match Validate.first_param b.Ir.bexpr with
    | Some p ->
      Alcotest.failf "binding '%s' reaches parameter '%s' — its gradient would \
                      be a silent zero" b.Ir.bname p
    | None -> ()) m.bindings;
  if List.exists (fun n -> String.length n >= 3 && String.sub n 0 3 = "foi") names then
    Alcotest.failf "param-bearing 'foi' must NOT hoist; got [%s]" (String.concat "; " names)

let test_meanfield_grad_drops_unrelated_params () =
  (* End to end, hoisting and the Reduce-zero fold together: infection_h0's
     rate mentions only beta_w
     and beta_b, so rate_grad must carry exactly those two. `gamma` appears
     nowhere in the rate — a Reduce of zero derivatives must not keep it alive. *)
  let m = compile_expect_ok meanfield_src in
  let inf = List.find (fun (t : Ir.transition) -> t.name = "infection_h0") m.transitions in
  Alcotest.(check (list string))
    "rate_grad carries exactly the parameters the rate depends on"
    [ "beta_w"; "beta_b" ] (List.map fst inf.rate_grad)

(* ── A `let` that reaches a parameter through a table or a forcing ──────────

   Hoisting a `let` into [model.bindings] is sound only when its body is
   param-free, because autodiff differentiates [BindingRef] to 0. A table cell
   and a forcing coefficient can each be a parameter, so a `let` reading either
   reaches that parameter and must stay inlined; hoisting it drops the
   parameter from [rate_grad], which the runtime reads as a derivative of
   exactly zero. *)

let grad_params (m : Ir.model) tname =
  match List.find_opt (fun (t : Ir.transition) -> t.Ir.name = tname) m.Ir.transitions with
  | Some t -> List.sort compare (List.map fst t.Ir.rate_grad)
  | None -> Alcotest.failf "transition %s missing" tname

let test_let_reading_param_valued_table_keeps_its_gradient () =
  let m = compile_expect_ok {|
time_unit = 'days
dimensions { age = [child, adult] }
compartments { S, I, R }
stratify(by = age)
parameters {
  beta  : rate
  gamma : rate
  sigma : positive dim 1
  I0    : count
}
tables { rel_inf[age] : positive = [1.0, sigma] }
let N = sum(a in age, S[a] + I[a] + R[a])
let wI = sum(a in age, rel_inf[a] * I[a])
transitions {
  infection[a in age] : S[a] --> I[a]  @ beta * S[a] * wI / N
  recovery[a in age]  : I[a] --> R[a]  @ gamma * I[a]
}
init {
  S[a in age] = 500 - I0
  I[a in age] = I0
}
simulate { from = 0 'days to = 80 'days }
|} in
  Alcotest.(check (list string))
    "d(infection)/d(sigma) is present: wI reads sigma through rel_inf"
    [ "beta"; "sigma" ] (grad_params m "infection_child");
  Alcotest.(check bool) "wI is not hoisted" false
    (List.exists (fun (b : Ir.binding) -> b.Ir.bname = "wI") m.Ir.bindings)

let test_let_reading_param_coefficient_forcing_keeps_its_gradient () =
  let m = compile_expect_ok {|
time_unit = 'days
compartments { S, I, R }
let N = S + I + R
parameters {
  beta  : rate
  gamma : rate
  alpha : probability
  I0    : count
}
forcing {
  seasonal : sinusoidal 'ratio {
    amplitude = alpha
    period    = 365.25
    phase     = 0.0
    baseline  = 1.0
  }
}
let pressure = seasonal(t) * I / N
transitions {
  infection : S --> I  @ beta * S * pressure
  recovery  : I --> R  @ gamma * I
}
init {
  S = 1000 - I0
  I = I0
}
simulate { from = 0 'days to = 80 'days }
|} in
  Alcotest.(check (list string))
    "d(infection)/d(alpha) is present: pressure reads alpha through seasonal"
    [ "alpha"; "beta" ] (grad_params m "infection");
  Alcotest.(check bool) "pressure is not hoisted" false
    (List.exists (fun (b : Ir.binding) -> b.Ir.bname = "pressure") m.Ir.bindings)

(* ── Reduce-zero folding: d(Σ tᵢ)/dp with every dtᵢ = 0 is a genuine zero ── *)

let test_reduce_of_zeros_folds_to_genuine_zero () =
  (* A mean-field denominator: rate = beta * I / Σ(N_h). `k` appears nowhere in
     the rate, so ∂rate/∂k ≡ 0 and must be dropped (absent key = genuine zero).

     The failure this pins: d(Reduce[..])/dk = Reduce[Const 0; Const 0] — a sum
     of zeros, not `Const 0.0`. If [simplify] cannot fold that Reduce, the
     quotient rule's `-f·g'` term survives, `Div, Const 0.0, _` never fires, and
     the whole O(H) denominator `g²` is emitted as ∂rate/∂k. That is the O(H²)
     IR blowup on a dense mean-field coupling: every parameter carries a copy of
     the global sum, squared. *)
  let n_glob = Ir.Reduce [ Ir.BindingRef "N_h0"; Ir.BindingRef "N_h1" ] in
  let rate = Ir.BinOp { op = Ir.Div;
    left  = Ir.BinOp { op = Ir.Mul; left = Ir.Param "beta"; right = Ir.Pop "I" };
    right = n_glob } in
  let grads = match Autodiff.differentiate_rate rate [ "beta"; "k" ] [] [] with
    | Ok g -> g
    | Error msg -> Alcotest.failf "differentiate_rate errored: %s" msg in
  (match List.assoc_opt "k" grads with
   | None -> ()
   | Some _ ->
     Alcotest.failf
       "∂(beta*I/Σ N_h)/∂k must fold to a genuine zero and be dropped; a \
        Reduce of zero derivatives kept it alive (O(H²) rate_grad blowup)");
  (* Negative control: beta's derivative is real and must survive. *)
  match List.assoc_opt "beta" grads with
  | Some (Ir.DEGrad _) -> ()
  | _ -> Alcotest.failf "∂/∂beta must survive as a real gradient"

let test_reduce_partial_zeros_keeps_live_terms () =
  (* The other side of the fold: Σ must not collapse when some term is live.
     rate = Σ(a*I, N_h0) — ∂/∂a = Σ(I, 0) = I, a real gradient. Guards against a
     fold that drops live summands. *)
  let rate = Ir.Reduce [ Ir.BinOp { op = Ir.Mul; left = Ir.Param "a"; right = Ir.Pop "I" };
                         Ir.BindingRef "N_h0" ] in
  let grads = match Autodiff.differentiate_rate rate [ "a" ] [] [] with
    | Ok g -> g
    | Error msg -> Alcotest.failf "differentiate_rate errored: %s" msg in
  match List.assoc_opt "a" grads with
  | Some (Ir.DEGrad (Ir.Pop "I")) -> ()
  | Some (Ir.DEGrad e) ->
    Alcotest.failf "∂(Σ(a*I, N_h0))/∂a must simplify to Pop I, got %s"
      (Yojson.Safe.to_string (Serde.expr_to_json e))
  | _ -> Alcotest.failf "∂/∂a must survive as a real gradient"

(* ── gh#275: WrtPop — ∂rate/∂compartment (rate_state_grad, the J_x ingredient) ── *)

let test_rate_state_grad_smooth () =
  (* Rate = beta * S * I. ∂/∂S = beta*I, ∂/∂I = beta*S (both nonzero), ∂/∂R = 0
     (dropped). differentiate_rate_state must emit exactly S and I, as real
     gradients — the on-diagonal J_x. *)
  let rate = Ir.BinOp { op = Ir.Mul;
                        left  = Ir.BinOp { op = Ir.Mul; left = Ir.Param "beta"; right = Ir.Pop "S" };
                        right = Ir.Pop "I" } in
  let grads = Autodiff.differentiate_rate_state rate [ "S"; "I"; "R" ] [] [] [] in
  Alcotest.(check (list string))
    "rate_state_grad emits S and I (nonzero), not R"
    [ "S"; "I" ] (List.map fst grads);
  List.iter (fun (c, de) -> match de with
    | Ir.DEGrad _ -> ()
    | Ir.DEUnsupported _ ->
      Alcotest.failf "∂rate/∂%s was refused; expected a real gradient" c) grads

let test_rate_state_grad_counts_repeated_popsum_member () =
  (* `I + I` normalises to PopSum ["I"; "I"], which the runtime evaluates as
     2·I. Its derivative w.r.t. I is therefore 2, and w.r.t. S is 0. *)
  let rate = Ir.PopSum [ "I"; "I" ] in
  (match Autodiff.differentiate_rate_state rate [ "S"; "I" ] [] [] [] with
   | [ ("I", Ir.DEGrad (Ir.Const k)) ] ->
     Alcotest.(check (float 0.0)) "d(I + I)/dI" 2.0 k
   | gs -> Alcotest.failf "expected exactly d/dI = Const 2, got %d entries"
             (List.length gs))

let test_simplify_fixpoint_terminates_on_nan () =
  (* A tree that already holds a NaN must not loop: nan <> nan under (=). *)
  let e = Ir.BinOp { op = Ir.Mul; left = Ir.Pop "S"; right = Ir.Const Float.nan } in
  ignore (Autodiff.simplify_fixpoint e)

(* gh#1207: simplify never folds literals to a non-finite value. JSON has no
   NaN or infinity, so a folded `Const nan` made the IR unreadable by the
   runtime; the operation is left for the evaluator, which reaches it only if
   the branch holding it is taken. A finite fold still happens. *)
let test_simplify_does_not_fold_to_non_finite () =
  let open Ir in
  let pow a b = BinOp { op = Pow; left = Const a; right = Const b } in
  let non_finite_folds = [
    "(-8) ^ 0.5", pow (-8.0) 0.5;
    "0 ^ -1", pow 0.0 (-1.0);
    "1e300 * 1e300", BinOp { op = Mul; left = Const 1e300; right = Const 1e300 };
    "1e308 + 1e308", BinOp { op = Add; left = Const 1e308; right = Const 1e308 };
    "-1e308 - 1e308", BinOp { op = Sub; left = Const (-1e308); right = Const 1e308 };
    "1e300 / 1e-300", BinOp { op = Div; left = Const 1e300; right = Const 1e-300 };
    "exp(1000)", UnOp { op = Exp; arg = Const 1000.0 };
  ] in
  List.iter (fun (what, e) ->
    match Autodiff.simplify_fixpoint e with
    | Const c -> Alcotest.failf "%s folded to the literal %h" what c
    | _ -> ()) non_finite_folds;
  (* The guard is on the result, not the operator: a finite power still folds. *)
  (match Autodiff.simplify_fixpoint (pow 4.0 0.5) with
   | Const c -> Alcotest.(check (float 0.0)) "4 ^ 0.5" 2.0 c
   | _ -> Alcotest.fail "4 ^ 0.5 did not fold");
  (* The unfolded power is kept with its folded operands. *)
  let e = BinOp { op = Pow; left = BinOp { op = Sub; left = Const 0.0; right = Const 8.0 };
                  right = Const 0.5 } in
  Alcotest.(check bool) "(0 - 8) ^ 0.5 keeps the power of -8"
    true (Autodiff.simplify_fixpoint e = pow (-8.0) 0.5)

(* gh#1207: a sub-expression of literals whose value is not finite is a
   located compile error (E520), wherever it stands. [recovery_rate] is
   spliced into the model below, on line 10. *)
let non_finite_src ?(extra_let = "") ?(i0 = "10") recovery_rate =
  Printf.sprintf {|time_unit = 'days
compartments { S, I, R }
let N = S + I + R%s
parameters {
  beta  : rate     in [0.001, 2.0]
  gamma : rate     in [0.001, 1.0]
}
transitions {
  infection : S --> I  @ beta * S * (I / N)
  recovery  : I --> R  @ %s
}
init {
  S = 990
  I = %s
}
simulate { from = 0 'days
  to = 50 'days }
|} extra_let recovery_rate i0

let compile_errors src =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh1207" src in
  Diagnostics.json_errors_mode := false;
  result

let test_non_finite_literal_is_e520 () =
  (* The issue's reproduction: the branch is never taken, and the literal is
     still a mistake. *)
  let src = non_finite_src
      "if I > 1000000 'count then (0 - 8) ^ 0.5 * gamma * I else gamma * I" in
  compile_expect_error_code ~code:"E520" ~contains:"(0 - 8) ^ 0.5" src;
  compile_expect_error_code ~code:"E520" ~contains:"evaluates to NaN" src;
  (match compile_errors src with
   | Ok _ -> Alcotest.fail "expected E520"
   | Error e ->
     Alcotest.(check (option int)) "E520 is located at the transition" (Some 10)
       (line_of_code ~code:"E520" e));
  (* log(0), 1 / 0 and an overflow are the other non-finite literals. *)
  compile_expect_error_code ~code:"E520" ~contains:"-infinity"
    (non_finite_src "gamma * I * log(0)");
  compile_expect_error_code ~code:"E520" ~contains:"evaluates to infinity"
    (non_finite_src "gamma * I * (1 / 0)");
  compile_expect_error_code ~code:"E520" ~contains:"evaluates to infinity"
    (non_finite_src "gamma * I * exp(1000)");
  (* A literal let and an initial condition are checked too. *)
  compile_expect_error_code ~code:"E520" ~contains:"let 'k'"
    (non_finite_src ~extra_let:"\nlet k = (0 - 8) ^ 0.5"
       "if I > 1000000 'count then k * gamma * I else gamma * I");
  compile_expect_error_code ~code:"E520" ~contains:"initial value of 'I'"
    (non_finite_src ~i0:"10 + 0 * (0 - 8) ^ 0.5" "gamma * I")

(* The check is on literal values only: the same operations on a parameter
   or a compartment, and finite literals, compile. *)
let test_finite_and_non_literal_powers_compile () =
  ignore (compile_expect_ok (non_finite_src "gamma * I * 4 ^ 0.5"));
  ignore (compile_expect_ok (non_finite_src "gamma * (0 - I) ^ 0.5"));
  ignore (compile_expect_ok (non_finite_src "gamma * I * log(I / N)"));
  ignore (compile_expect_ok (non_finite_src "gamma * I / (I - I)"))

(* gh#1207: the writer refuses a non-finite [Const] rather than emit the
   bare token NaN or Infinity, which is not JSON and which the runtime cannot
   read. E520 and [simplify] keep a compiled model from holding one, so this
   is an internal invariant: the failure names it instead of producing an
   unreadable file. *)
let test_serde_refuses_non_finite_const () =
  List.iter (fun v ->
    match Serde.expr_to_json (Ir.BinOp { op = Ir.Mul; left = Ir.Pop "S"; right = Ir.Const v }) with
    | j -> Alcotest.failf "Const %h was written as %s" v (Yojson.Safe.to_string j)
    | exception Invalid_argument msg ->
      Alcotest.(check bool) (Printf.sprintf "message names the invariant: %s" msg)
        true (contains_substring ~needle:"non-finite" msg))
    [Float.nan; Float.infinity; Float.neg_infinity];
  (* A finite constant is written as before. *)
  Alcotest.(check string) "finite Const" {|{"const":2.5}|}
    (Yojson.Safe.to_string (Serde.expr_to_json (Ir.Const 2.5)))

(* Unary minus binds looser than `^`, as in mathematics: `-x^2` is `-(x^2)`.
   The constant is folded at compile time, so its value shows the parse:
   `5 + -2^2` is 1 under that reading and 9 if the minus bound the 2. *)
let test_unary_minus_binds_looser_than_power () =
  let value_of body =
    let m = compile_expect_ok (Printf.sprintf {|
compartments { S, I, R }
parameters { beta : rate  gamma : rate }
let k : rate = %s
transitions {
  infection : S --> I @ beta * S * I / (S + I + R)
  recovery  : I --> R @ k * gamma * I
}
init { S = 990  I = 10 }
simulate { from = 0 'days to = 10 'days }
|} body) in
    match m.Ir.constants with
    | [ c ] -> c.Ir.c_value
    | cs -> Alcotest.failf "expected one constant, got %d" (List.length cs)
  in
  Alcotest.(check (float 1e-12)) "5 + -2^2 is 5 - (2^2)" 1.0 (value_of "5 + -2^2");
  Alcotest.(check (float 1e-12)) "5 + (-2)^2 keeps its parentheses" 9.0
    (value_of "5 + (-2)^2");
  Alcotest.(check (float 1e-12)) "a negative exponent still parses" 0.5
    (value_of "4 ^ -0.5");
  Alcotest.(check (float 1e-12)) "unary minus still binds tighter than *" 6.0
    (value_of "10 + -2 * 2")

(* gh#1207: a typed `let` is a model constant, evaluated by the expander and
   written as `{"name", "value", "kind"}`, not as an expression; a NaN value
   there made the IR unreadable just as a folded `Const nan` did. It is E520,
   at the `let` (line 4 of [non_finite_src]). *)
let test_non_finite_typed_let_constant_is_e520 () =
  let src = non_finite_src ~extra_let:"\nlet k : rate = (0 - 8) ^ 0.5"
      "if I > 1000000 'count then k * I else gamma * I" in
  compile_expect_error_code ~code:"E520" ~contains:"constant 'k'" src;
  compile_expect_error_code ~code:"E520" ~contains:"evaluates to NaN" src;
  (match compile_errors src with
   | Ok _ -> Alcotest.fail "expected E520"
   | Error e ->
     Alcotest.(check (option int)) "E520 is located at the let" (Some 4)
       (line_of_code ~code:"E520" e));
  (* A finite typed constant still compiles. *)
  ignore (compile_expect_ok (non_finite_src ~extra_let:"\nlet k : rate = 4 ^ -0.5"
                               "if I > 1000000 'count then k * I else gamma * I"))

(* The constant writer refuses a non-finite value, like [expr_to_json]. *)
let test_serde_refuses_non_finite_model_constant () =
  match Serde.constant_to_json { Ir.c_name = "k"; c_value = Float.nan; c_kind = Ir.Rate } with
  | j -> Alcotest.failf "constant NaN was written as %s" (Yojson.Safe.to_string j)
  | exception Invalid_argument msg ->
    Alcotest.(check bool) (Printf.sprintf "message names the invariant: %s" msg)
      true (contains_substring ~needle:"non-finite" msg)

(* E520 reaches the expressions of a quantity. *)
let test_non_finite_literal_in_quantity_is_e520 () =
  let src = non_finite_src "gamma * I" ^ "quantities { bad = final(I * (0 - 8) ^ 0.5) }\n" in
  compile_expect_error_code ~code:"E520" ~contains:"quantity 'bad'" src;
  ignore (compile_expect_ok (non_finite_src "gamma * I" ^ "quantities { ok = final(I * 4 ^ 0.5) }\n"))

(* gh#1207: the constant fold runs after E520, on table cells
   it substitutes, and folded `1e300 * 1e300` to infinity, which the writer
   then refused (an uncaught exception, exit 2). An overflowing literal
   product is left unfolded, as the unfolded model has it. *)
let test_constant_fold_does_not_fold_an_overflow () =
  let src = {|
    time_unit = 'days
    dimensions { patch = [p0, p1] }
    compartments { S, I }
    stratify(by = patch)
    parameters { beta : rate }
    tables { W[src: patch, dst: patch] : positive = [[0.0, 1e300], [1e300, 0.0]] }
    let N[l in patch] = S[l] + I[l]
    transitions {
      infection[l in patch] : S[l] --> I[l]
        @ beta * S[l] * sum(q in patch, W[l, q] * 1e300 * I[q] / N[q])
      recovery[l in patch] : I[l] --> S[l]  @ beta * I[l]
    }
    init { S_p0 = 990  I_p0 = 10  S_p1 = 1000 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let m = match Compiler.compile ~name:"overflow_cell" src with
    | Ok m -> m | Error e -> Alcotest.failf "compile failed: %s" e in
  (match Serde.model_to_string m with
   | _ -> ()
   | exception Invalid_argument msg -> Alcotest.failf "the IR could not be written: %s" msg);
  (* The fold still drops the zero cells: one term per row is left, which is
     no longer a sum. *)
  Alcotest.(check int) "zero cells dropped" 0 (max_foi_reduce_terms m)

let test_rate_state_grad_nonsmooth_refused () =
  (* Rate = floor(S) * beta. ∂/∂S reaches floor(state) — nonsmooth (a step at
     each integer) — so it must be a loud DEUnsupported (URNonsmoothState), never
     a silent zero or a bogus gradient. *)
  let rate = Ir.BinOp { op = Ir.Mul;
                        left  = Ir.UnOp { op = Ir.Floor; arg = Ir.Pop "S" };
                        right = Ir.Param "beta" } in
  let grads = Autodiff.differentiate_rate_state rate [ "S" ] [] [] [] in
  match List.assoc_opt "S" grads with
  | Some (Ir.DEUnsupported { code = Ir.URNonsmoothState; _ }) -> ()
  | Some (Ir.DEGrad _) ->
    Alcotest.failf "floor(S) must be refused, not silently differentiated"
  | Some (Ir.DEUnsupported { code; _ }) ->
    Alcotest.failf "expected URNonsmoothState, got %s" (Ir.unsupported_reason_name code)
  | None -> Alcotest.failf "floor(S) ∂/∂S was dropped; must be a loud DEUnsupported"

let test_rate_state_grad_through_binding () =
  (* The subtle arm: a hoisted binding N = PopSum[S;I;R] (a force-of-infection
     normalizer), rate = beta * S * I / N. ∂rate/∂S must see both the direct S
     and N's dependence on S (∂N/∂S = 1, via the binding recursion). It must be a
     real gradient — proving BindingRef inverts to state-bearing under WrtPop. *)
  let bindings = [ { Ir.bname = "N"; bexpr = Ir.PopSum [ "S"; "I"; "R" ] } ] in
  let rate = Ir.BinOp { op = Ir.Div;
    left  = Ir.BinOp { op = Ir.Mul;
              left  = Ir.BinOp { op = Ir.Mul; left = Ir.Param "beta"; right = Ir.Pop "S" };
              right = Ir.Pop "I" };
    right = Ir.BindingRef "N" } in
  let grads = Autodiff.differentiate_rate_state rate [ "S" ] [] [] bindings in
  match List.assoc_opt "S" grads with
  | Some (Ir.DEGrad _) -> ()
  | _ -> Alcotest.failf "∂rate/∂S through binding N must be a real gradient (binding recursion)"

(* ── gh#952: power-rule derivatives at a zero base ── *)

(* Evaluates an emitted derivative with the Rust runtime's default semantics
   (rust/crates/sim/src/resolved_expr.rs, `allow_degenerate_rates` off):
   division by zero, log of a non-positive number, and a non-finite power are
   NaN, and a conditional evaluates only the branch it takes. A derivative
   that is finite here is finite when the runtime evaluates it. *)
let rec eval_like_runtime pops params (e : Ir.expr) : float =
  let ev = eval_like_runtime pops params in
  match e with
  | Ir.Const c | Ir.UnitLiteral { value = c; _ } -> c
  | Ir.Pop n -> List.assoc n pops
  | Ir.Param n -> List.assoc n params
  | Ir.UncheckedDim u -> ev u.inner
  | Ir.Cond c -> if ev c.pred > 0.0 then ev c.then_ else ev c.else_
  | Ir.UnOp { op; arg } ->
    let a = ev arg in
    (match op with
     | Ir.Neg -> -. a
     | Ir.Exp -> exp a
     | Ir.Log -> if a > 0.0 then log a else Float.nan
     | _ -> Alcotest.failf "eval_like_runtime: unexpected unary op")
  | Ir.BinOp { op; left; right } ->
    let a = ev left and b = ev right in
    (match op with
     | Ir.Add -> a +. b
     | Ir.Sub -> a -. b
     | Ir.Mul -> a *. b
     | Ir.Div -> if b = 0.0 then Float.nan else a /. b
     | Ir.Pow -> let r = a ** b in if Float.is_finite r then r else Float.nan
     | Ir.Gt -> if a > b then 1.0 else 0.0
     | Ir.Lt -> if a < b then 1.0 else 0.0
     | _ -> Alcotest.failf "eval_like_runtime: unexpected binary op")
  | _ -> Alcotest.failf "eval_like_runtime: unexpected node %s"
           (Yojson.Safe.to_string (Serde.expr_to_json e))

let pow_ e g = Ir.BinOp { op = Ir.Pow; left = e; right = g }

(* The emitted ∂rate/∂param (WrtParam) or ∂rate/∂compartment (WrtPop). *)
let emitted_grad ~wrt rate =
  let entry = match wrt with
    | `Param p ->
      (match Autodiff.differentiate_rate rate [ p ] [] [] with
       | Ok g -> List.assoc_opt p g
       | Error msg -> Alcotest.failf "differentiate_rate errored: %s" msg)
    | `Pop c -> List.assoc_opt c (Autodiff.differentiate_rate_state rate [ c ] [] [] [])
  in
  match entry with
  | Some (Ir.DEGrad e) -> e
  | Some (Ir.DEUnsupported _) -> Alcotest.fail "power derivative was refused"
  | None -> Alcotest.fail "power derivative was dropped as a genuine zero"

let check_pow_grad name ~wrt rate ~pops ~params expected =
  let got = eval_like_runtime pops params (emitted_grad ~wrt rate) in
  Alcotest.(check (float 1e-12)) name expected got

let test_pow_grad_constant_exponent_at_zero_base () =
  (* ∂(I²)/∂I = 2I. The general rule emits I²·(2·(1/I)), which is NaN at
     I = 0 where the true derivative is 0. *)
  let rate = pow_ (Ir.Pop "I") (Ir.Const 2.0) in
  check_pow_grad "∂(I²)/∂I at I = 0" ~wrt:(`Pop "I") rate ~pops:[ "I", 0.0 ] ~params:[] 0.0;
  check_pow_grad "∂(I²)/∂I at I = 3" ~wrt:(`Pop "I") rate ~pops:[ "I", 3.0 ] ~params:[] 6.0;
  (* The same rule with a parameter base: ∂(a²)/∂a = 2a. *)
  let rate = pow_ (Ir.Param "a") (Ir.Const 2.0) in
  check_pow_grad "∂(a²)/∂a at a = 0" ~wrt:(`Param "a") rate ~pops:[] ~params:[ "a", 0.0 ] 0.0

let test_pow_grad_parameter_exponent_at_zero_base () =
  (* ∂(I^α)/∂α = I^α·ln I → 0 as I → 0 (α > 0). The general rule emits
     I^α·log(I), which is NaN at I = 0. *)
  let rate = pow_ (Ir.Pop "I") (Ir.Param "alpha") in
  check_pow_grad "∂(I^α)/∂α at I = 0" ~wrt:(`Param "alpha") rate
    ~pops:[ "I", 0.0 ] ~params:[ "alpha", 0.97 ] 0.0;
  check_pow_grad "∂(I^α)/∂α at I = 5" ~wrt:(`Param "alpha") rate
    ~pops:[ "I", 5.0 ] ~params:[ "alpha", 0.97 ] (5.0 ** 0.97 *. log 5.0);
  (* ∂(I^α)/∂I = α·I^(α−1): 0 at I = 0 for α > 1. *)
  check_pow_grad "∂(I^α)/∂I at I = 0, α = 1.5" ~wrt:(`Pop "I") rate
    ~pops:[ "I", 0.0 ] ~params:[ "alpha", 1.5 ] 0.0;
  check_pow_grad "∂(I^α)/∂I at I = 4, α = 1.5" ~wrt:(`Pop "I") rate
    ~pops:[ "I", 4.0 ] ~params:[ "alpha", 1.5 ] 3.0

let test_pow_grad_genuine_singularity_stays_nonfinite () =
  (* For 0 < α < 1, ∂(I^α)/∂I = α·I^(α−1) is infinite at I = 0. No finite
     value is correct there, so the emitted derivative must not produce one. *)
  let rate = pow_ (Ir.Pop "I") (Ir.Param "alpha") in
  let got = eval_like_runtime [ "I", 0.0 ] [ "alpha", 0.5 ]
      (emitted_grad ~wrt:(`Pop "I") rate) in
  Alcotest.(check bool) "∂(I^0.5)/∂I at I = 0 is non-finite" false (Float.is_finite got)

let test_pow_grad_both_sides_vary_matches_finite_difference () =
  (* Base and exponent both depend on the parameter: f = a + 1, g = a·k.
     Checks the full rule against a central finite difference at an interior
     point, where the general and corrected rules must agree. *)
  let rate = pow_ (Ir.BinOp { op = Ir.Add; left = Ir.Param "a"; right = Ir.Const 1.0 })
      (Ir.BinOp { op = Ir.Mul; left = Ir.Param "a"; right = Ir.Param "k" }) in
  let value a = eval_like_runtime [] [ "a", a; "k", 0.7 ] rate in
  let a = 1.3 and h = 1e-6 in
  let fd = (value (a +. h) -. value (a -. h)) /. (2.0 *. h) in
  let got = eval_like_runtime [] [ "a", a; "k", 0.7 ]
      (emitted_grad ~wrt:(`Param "a") rate) in
  Alcotest.(check (float 1e-6)) "∂((a+1)^(a·k))/∂a matches central FD" fd got

(* ── gh#275 §1h: ∂projection/∂compartment for a DerivedExpr projection ── *)

let test_differentiate_projection_derivedexpr () =
  (* A nonlinear prevalence projection I/N with N = PopSum[S;I;R] (a binding).
     ∂(I/N)/∂{S,I,R} are all real (quotient rule through the binding) —
     differentiate_projection must emit them, reusing differentiate_rate_state. *)
  let bindings = [ { Ir.bname = "N"; bexpr = Ir.PopSum [ "S"; "I"; "R" ] } ] in
  let proj = Ir.DerivedExpr (Ir.BinOp { op = Ir.Div; left = Ir.Pop "I"; right = Ir.BindingRef "N" }) in
  let grads = Autodiff.differentiate_projection proj [ "S"; "I"; "R" ] [] [] bindings in
  Alcotest.(check (list string))
    "∂(I/N)/∂compartment emits S, I, R"
    [ "S"; "I"; "R" ] (List.map fst grads);
  List.iter (fun (c, de) -> match de with
    | Ir.DEGrad _ -> ()
    | Ir.DEUnsupported _ ->
      Alcotest.failf "∂(I/N)/∂%s was refused; expected a real gradient" c) grads

let test_differentiate_projection_linear_is_empty () =
  (* A linear projection (CurrentPop) is a trivial selection, not a nonlinear
     function of state — differentiate_projection emits nothing (the factor-2
     chain handles it directly). *)
  let grads = Autodiff.differentiate_projection (Ir.CurrentPop "I") [ "S"; "I" ] [] [] [] in
  Alcotest.(check (list string)) "linear projection → no projection gradient"
    [] (List.map fst grads)

(* ── gh#275 §1c: WrtParam over initial conditions (ic_grad, the S(t_start) seed) ── *)

let test_ic_grad_parameterized () =
  (* Initial condition S = N0 - I0. ∂/∂N0 = +1, ∂/∂I0 = -1 — both real, nonzero
     gradients; ∂/∂beta = 0 (dropped). differentiate_ic emits exactly N0, I0. *)
  let ic = Ir.BinOp { op = Ir.Sub; left = Ir.Param "N0"; right = Ir.Param "I0" } in
  let grads = Autodiff.differentiate_ic ic [ "N0"; "I0"; "beta" ] [] [] in
  Alcotest.(check (list string))
    "ic_grad emits N0 and I0 (nonzero), not beta"
    [ "N0"; "I0" ] (List.map fst grads);
  List.iter (fun (p, de) -> match de with
    | Ir.DEGrad _ -> ()
    | Ir.DEUnsupported _ ->
      Alcotest.failf "∂init/∂%s was refused; expected a real gradient" p) grads

let test_ic_grad_constant_dropped () =
  (* A constant initial condition (I = 10) has no parameter dependence → empty
     grad_map (an absent key is a genuine zero, exactly as for a rate). *)
  let grads = Autodiff.differentiate_ic (Ir.Const 10.0) [ "N0"; "I0" ] [] [] in
  Alcotest.(check (list string)) "constant IC → no ic_grad entries" [] (List.map fst grads)

(* ── gh#275 §1g: ∂amount/∂θ on scheduled actions (the event-jump source term) ── *)

let test_action_grad_emitted_per_smooth_action () =
  (* add(I, seed) → count_grad = {seed: 1}; transfer(fraction = cov * eff)
     → fraction_grad = {cov: eff, eff: cov}; set V = v0 → value_grad = {v0: 1}.
     A parameter the amount does not read (beta) is dropped; a constant amount
     emits nothing; AbsoluteTransfer is passed through untouched (its min jump
     is nonsmooth — the gradient gate refuses it, nothing to emit). *)
  let params = [ "seed"; "cov"; "eff"; "v0"; "beta" ] in
  let d = Autodiff.differentiate_action params [] [] in
  let keys = function
    | Ir.AddAction a -> List.map fst a.Ir.add_count_grad
    | Ir.Set s -> List.map fst s.Ir.value_grad
    | Ir.FractionTransfer ft -> List.map fst ft.Ir.fraction_grad
    | Ir.AbsoluteTransfer _ -> []
    | Ir.GroupedTransfer { amount = Ir.GroupedFraction { fraction_grad; _ }; _ } ->
      List.map fst fraction_grad
    | Ir.GroupedTransfer { amount = Ir.GroupedCount _; _ } -> []
  in
  let add = d (Ir.AddAction { Ir.add_compartment = "I"; Ir.add_count = Ir.Param "seed";
                              Ir.add_count_grad = [] }) in
  Alcotest.(check (list string)) "add(I, seed) differentiates in seed only" [ "seed" ] (keys add);
  (match add with
   | Ir.AddAction { Ir.add_count_grad = [ ("seed", Ir.DEGrad (Ir.Const 1.0)) ]; _ } -> ()
   | _ -> Alcotest.fail "∂seed/∂seed must be the constant 1");
  let ft = d (Ir.FractionTransfer
                { Ir.src = "S"; Ir.dst = Some "V";
                  Ir.fraction = Ir.BinOp { op = Ir.Mul; left = Ir.Param "cov"; right = Ir.Param "eff" };
                  Ir.fraction_grad = [] }) in
  Alcotest.(check (list string)) "a product fraction differentiates in both factors"
    [ "cov"; "eff" ] (keys ft);
  (match ft with
   | Ir.FractionTransfer { Ir.fraction_grad = [ ("cov", Ir.DEGrad (Ir.Param "eff"));
                                                 ("eff", Ir.DEGrad (Ir.Param "cov")) ]; _ } -> ()
   | _ -> Alcotest.fail "∂(cov·eff)/∂cov = eff and ∂/∂eff = cov");
  let set = d (Ir.Set { Ir.compartment = "V"; Ir.value = Ir.Param "v0"; Ir.value_grad = [] }) in
  Alcotest.(check (list string)) "set V = v0 differentiates in v0" [ "v0" ] (keys set);
  let const_add = d (Ir.AddAction { Ir.add_compartment = "I"; Ir.add_count = Ir.Const 10.0;
                                    Ir.add_count_grad = [] }) in
  Alcotest.(check (list string)) "a constant amount emits no gradient" [] (keys const_add);
  let abs_in = Ir.AbsoluteTransfer { Ir.src = "S"; Ir.dst = Some "V"; Ir.count = Ir.Param "seed" } in
  Alcotest.(check bool) "AbsoluteTransfer is passed through unchanged" true (d abs_in = abs_in)

let test_action_grad_reaches_the_ir () =
  (* End to end through the compiler: the golden `seir_vaccine` declares
     `transfer(fraction = vacc_frac, from = S, to = V)`; its IR must carry
     fraction_grad = {vacc_frac: 1}, and the wire key must be the one the Rust
     reader expects (`fraction_grad`). *)
  let src = read_file (Filename.concat golden_dir "seir_vaccine.camdl") in
  match Compiler.compile ~name:"seir_vaccine" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let iv = List.find (fun (iv : Ir.intervention) -> iv.Ir.name = "sia_round_1") m.Ir.interventions in
    (match iv.Ir.actions with
     | [ Ir.FractionTransfer { Ir.fraction_grad = [ ("vacc_frac", Ir.DEGrad (Ir.Const 1.0)) ]; _ } ] -> ()
     | _ -> Alcotest.fail "sia_round_1 must carry fraction_grad = {vacc_frac: 1}");
    let json = Serde.model_to_string m in
    Alcotest.(check bool) "the wire key is fraction_grad" true
      (let needle = "\"fraction_grad\"" in
       let rec find i = i + String.length needle <= String.length json
                        && (String.sub json i (String.length needle) = needle || find (i + 1)) in
       find 0)

let test_ic_grad_floor_param_is_genuine_zero () =
  (* floor(I0): ∂/∂I0 = 0 a.e. w.r.t. a parameter (the deliberate WrtParam Floor
     rule — same as a rate), so differentiate_ic drops it (an absent key is a
     genuine zero). It is not emitted as a loud DEUnsupported here; the Rust
     gradient gate is what refuses estimating such a parameter (I0 appears in the
     IC expression but has no ic_grad entry), so the end-to-end behaviour is still
     a refusal, never a silent-zero gradient. *)
  let ic = Ir.UnOp { op = Ir.Floor; arg = Ir.Param "I0" } in
  let grads = Autodiff.differentiate_ic ic [ "I0" ] [] [] in
  Alcotest.(check (list string)) "floor(I0) → no ic_grad entry (∂/∂param = 0 a.e.)"
    [] (List.map fst grads)

let test_fourier_autodiff_emitted () =
  (* gh#119/gh#59: a parameter that is a Fourier harmonic coefficient must get
     a real derivative through the forcing closed form (not a dropped/silent
     zero, and not Unsupported). Rate = the forcing itself; ∂/∂a1 is the
     cos term, so a nonzero entry must be emitted. *)
  let f : Ir.fourier =
    { period = Ir.Const 365.0; harmonics = [ (Ir.Param "a1", Ir.Const 0.0) ] } in
  let tf : Ir.time_function = { name = "f"; kind = Ir.Fourier f; dim = (0, 0); lag = None; data_source = None } in
  let rate = Ir.TimeFunc "f" in
  match Autodiff.differentiate_rate rate [ "a1" ] [ tf ] [] with
  | Error msg -> Alcotest.failf "Fourier differentiate errored: %s" msg
  | Ok grads ->
    (match List.assoc_opt "a1" grads with
     | Some _ -> ()  (* emitted a (nonzero) cos derivative — Known, not dropped *)
     | None -> Alcotest.failf "Fourier ∂/∂a1 was dropped (expected a cos term)")

let test_periodic_forcing_coeff_omitted () =
  (* gh#119/gh#215/gh#342: a parameter that is a periodic step value is a live
     coefficient (the Rust runtime evaluates it per-step), so the model must
     compile. Its gradient is not emitted; in its place is a serialized coded
     DEUnsupported{URPeriodicCoeff}, so the fit-time preflight refuses a NUTS fit
     that depends on it, while forward sim and gradient-free IF2/PF still use the
     live value. Dropping the entry would read as a zero gradient; a hard compile
     error would break forward sim / IF2 / PF too. *)
  let p : Ir.periodic =
    { period = Ir.Const 7.0; values = [ Ir.Param "v0"; Ir.Const 1.0 ] } in
  let tf : Ir.time_function = { name = "g"; kind = Ir.Periodic p; dim = (0, 0); lag = None; data_source = None } in
  let rate = Ir.TimeFunc "g" in
  match Autodiff.differentiate_rate rate [ "v0" ] [ tf ] [] with
  | Error msg -> Alcotest.failf
      "a periodic step-value param must compile (as a coded refusal), got error: %s" msg
  | Ok grads ->
    (match List.assoc_opt "v0" grads with
     | Some (Ir.DEUnsupported { code = Ir.URPeriodicCoeff; _ }) -> ()
     | Some (Ir.DEGrad _) -> Alcotest.failf "periodic ∂/∂v0 must be a coded refusal, not a DEGrad"
     | Some (Ir.DEUnsupported _) -> Alcotest.failf "periodic ∂/∂v0: expected URPeriodicCoeff, got a different code"
     | None -> Alcotest.failf "periodic ∂/∂v0 must now be present as DEUnsupported (was dropped pre-3b)")

let test_structural_forcing_coeff_errors () =
  (* gh#119/gh#215: a parameter that drives structural forcing data (an
     interpolation knot, a piecewise step, a spline basis coefficient) cannot
     be a live coefficient at all — those arrays are precomputed at
     construction. This must be a hard compile error naming the parameter and
     calling the data structural (the Rust runtime also rejects it at IR-load
     via eval_structural). *)
  let i : Ir.interpolated =
    { source = Ir.Knots { times = [ Ir.Const 0.0; Ir.Const 1.0 ];
                          values = [ Ir.Param "knot0"; Ir.Const 1.0 ] };
      method_ = "linear" } in
  let tf : Ir.time_function = { name = "g"; kind = Ir.Interpolated i; dim = (0, 0); lag = None; data_source = None } in
  let rate = Ir.TimeFunc "g" in
  match Autodiff.differentiate_rate rate [ "knot0" ] [ tf ] [] with
  | Ok _ -> Alcotest.failf "expected a structural compile error for a param in an interpolation knot"
  | Error msg ->
    Alcotest.(check bool) "names the param and calls the data structural"
      true (contains_substring ~needle:"knot0" msg
            && contains_substring ~needle:"structural" msg)

let test_periodic_param_in_rate_compiles () =
  (* gh#119/gh#215 regression: a full model with a periodic forcing whose step
     value is a parameter, referenced in a transition rate, must compile to IR;
     an E600 refusal there broke forward sim and IF2/PF for it. *)
  let m = compile_expect_ok {|
time_unit = 'days
compartments { S, I }
parameters {
  beta  : rate
  wpeak : real
  S0    : count
  I0    : count
}
let N = S + I
forcing {
  weekly : periodic 'ratio {
    period = 7
    values = [wpeak, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
  }
}
transitions { infection : S --> I @ beta * weekly(t) * S * I / N }
init { S = S0  I = I0 }
simulate { from = 0 'days  to = 30 'days }
scenarios { baseline { set = { beta = 0.3
      wpeak = 1.5
      S0 = 990
      I0 = 10 } } }
|} in
  (* gh#342: a Periodic step-value coefficient's gradient is not emitted; in its
     place is a serialized coded DEUnsupported{URPeriodicCoeff}, so the fit-time
     preflight refuses a NUTS fit that depends on it. Forward sim / IF2 / PF
     still use the live value. *)
  List.iter (fun (t : Ir.transition) ->
    match List.assoc_opt "wpeak" t.rate_grad with
    | Some (Ir.DEUnsupported { code = Ir.URPeriodicCoeff; _ }) -> ()
    | Some (Ir.DEGrad _) ->
      Alcotest.failf "wpeak (periodic) must be a coded refusal, not a DEGrad, in '%s'" t.name
    | Some (Ir.DEUnsupported _) ->
      Alcotest.failf "wpeak: expected URPeriodicCoeff, got a different refusal code in '%s'" t.name
    | None ->
      Alcotest.failf "wpeak (periodic) must now be present as DEUnsupported in rate_grad of '%s' (was dropped pre-3b)" t.name)
    m.Ir.transitions

(* ── Observation / σ² gradient driver ───────────────────────────────────────── *)

let test_obs_grad_nonderived_projection () =
  (* Poisson obs: rate = rho * projected, projection = CumulativeFlow "inc"
     (θ-independent given the fixed trajectory). [Projected] is left in place and
     differentiates to a genuine zero, so ∂rate/∂rho = projected. A param not in
     the arg (beta) is a genuine zero → absent key. *)
  let rate = Ir.BinOp { op = Ir.Mul; left = Ir.Param "rho"; right = Ir.Projected } in
  let lik = Ir.Poisson { rate = { Ir.expr = rate; Ir.grad = []; Ir.proj_grad = None; Ir.flow_grad = [] } } in
  match Autodiff.differentiate_likelihood (Ir.CumulativeFlow "inc") lik [ "rho"; "beta" ] [] [] with
  | Ir.Poisson pl ->
    (match List.assoc_opt "rho" pl.rate.grad with
     | Some (Ir.DEGrad Ir.Projected) -> ()
     | Some _ -> Alcotest.failf "rate_grad[rho]: expected DEGrad Projected"
     | None -> Alcotest.failf "rate_grad[rho] missing");
    Alcotest.(check bool) "beta (genuine zero) omitted from rate_grad"
      false (List.mem_assoc "beta" pl.rate.grad)
  | _ -> Alcotest.failf "likelihood variant changed unexpectedly"

let test_obs_grad_parametric_derived_projection () =
  (* Poisson obs: rate = rho * projected, projection = DerivedExpr (qgam * P).
     Inlining projected → (qgam·P) makes rate = rho·(qgam·P), so the chain rule
     reaches ∂projected/∂qgam:  ∂rate/∂qgam = rho·P,  ∂rate/∂rho = qgam·P.
     This is the headline gh#180 case — a parametric DerivedExpr projection. *)
  let rate = Ir.BinOp { op = Ir.Mul; left = Ir.Param "rho"; right = Ir.Projected } in
  let lik = Ir.Poisson { rate = { Ir.expr = rate; Ir.grad = []; Ir.proj_grad = None; Ir.flow_grad = [] } } in
  let proj = Ir.DerivedExpr (Ir.BinOp { op = Ir.Mul; left = Ir.Param "qgam"; right = Ir.Pop "P" }) in
  let expect_qgam = Ir.BinOp { op = Ir.Mul; left = Ir.Param "rho";  right = Ir.Pop "P" } in
  let expect_rho  = Ir.BinOp { op = Ir.Mul; left = Ir.Param "qgam"; right = Ir.Pop "P" } in
  match Autodiff.differentiate_likelihood proj lik [ "qgam"; "rho" ] [] [] with
  | Ir.Poisson pl ->
    let grad p = match List.assoc_opt p pl.rate.grad with
      | Some (Ir.DEGrad e) -> e
      | Some (Ir.DEUnsupported _) -> Alcotest.failf "%s: unexpected DEUnsupported" p
      | None -> Alcotest.failf "%s: missing rate_grad entry" p in
    Alcotest.(check bool) "∂rate/∂qgam = rho·P (chain rule through DerivedExpr)"
      true (grad "qgam" = expect_qgam);
    Alcotest.(check bool) "∂rate/∂rho = qgam·P"
      true (grad "rho" = expect_rho)
  | _ -> Alcotest.failf "likelihood variant changed unexpectedly"

let test_obs_grad_structural_forcing_is_coded_refusal () =
  (* A likelihood argument driving a structural forcing coefficient becomes a
     coded DEUnsupported (URStructuralForcing) — the obs path is omit-and-refuse,
     not the rate path's E600, so forward sim / IF2 / PF still work and a
     gradient fit is refused. *)
  let i : Ir.interpolated =
    { source = Ir.Knots { times = [ Ir.Const 0.0; Ir.Const 1.0 ];
                          values = [ Ir.Param "knot0"; Ir.Const 1.0 ] };
      method_ = "linear" } in
  let tf : Ir.time_function = { name = "g"; kind = Ir.Interpolated i; dim = (0, 0); lag = None; data_source = None } in
  let lik = Ir.Poisson { rate = { Ir.expr = Ir.TimeFunc "g"; Ir.grad = []; Ir.proj_grad = None; Ir.flow_grad = [] } } in
  match Autodiff.differentiate_likelihood (Ir.CumulativeFlow "inc") lik [ "knot0" ] [ tf ] [] with
  | Ir.Poisson pl ->
    (match List.assoc_opt "knot0" pl.rate.grad with
     | Some (Ir.DEUnsupported { code = Ir.URStructuralForcing; _ }) -> ()
     | Some _ -> Alcotest.failf "rate_grad[knot0]: expected DEUnsupported URStructuralForcing"
     | None -> Alcotest.failf "structural-forcing param must produce a coded refusal, not be dropped")
  | _ -> Alcotest.failf "likelihood variant changed unexpectedly"

let test_sigma_sq_grad_emitted () =
  (* σ² = phi · S (a rate-context overdispersion variance, no Projected node).
     differentiate_overdispersion fills sigma_sq_grad[phi] = DEGrad (Pop "S"). *)
  let sigma_sq = Ir.BinOp { op = Ir.Mul; left = Ir.Param "phi"; right = Ir.Pop "S" } in
  let t : Ir.transition =
    { name = "inf"; stoichiometry = []; rate = Ir.Const 1.0; metadata = None;
      draw_method = Ir.DrawOverdispersed { sigma_sq; sigma_sq_grad = [] };
      rate_grad = []; rate_state_grad = []; lineage = None } in
  match Autodiff.differentiate_overdispersion [ t ] [ "phi"; "beta" ] [] [] with
  | [ { draw_method = Ir.DrawOverdispersed { sigma_sq_grad; _ }; _ } ] ->
    (match List.assoc_opt "phi" sigma_sq_grad with
     | Some (Ir.DEGrad (Ir.Pop "S")) -> ()
     | _ -> Alcotest.failf "sigma_sq_grad[phi]: expected DEGrad (Pop S)");
    Alcotest.(check bool) "beta (genuine zero) omitted from sigma_sq_grad"
      false (List.mem_assoc "beta" sigma_sq_grad)
  | _ -> Alcotest.failf "unexpected transition shape after overdispersion autodiff"

let test_trig_pi_reserved () =
  (* Declaring a parameter named `pi` is rejected. *)
  let src = {|
    time_unit = 'days
    compartments { S }
    parameters { pi : rate  in [0.001, 1.0] }
    transitions { dummy : S --> @ pi * S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"pi_reserved_test" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Ok d ->
    let n = count_diags_with_code d.ctx.diags.diags "E100" in
    Alcotest.(check bool) "E100 fired on parameter shadowing pi"
      true (n > 0)
  | Error _ -> ()

(* ── Time function expansion ─────────────────────────────────────────────────
   Compile a model with a sinusoidal forcing function.
   1. The time_functions list must be non-empty.
   2. The rate expression must contain Ir.TimeFunc, not Ir.Const 0.0. *)

let test_sinusoidal_time_func () =
  let src = {|
    compartments { S, I, R }
    parameters {
      gamma : rate
      N0    : count
      I0    : count
    }
    forcing {
      seasonal : sinusoidal 'ratio {
        amplitude = 0.3
        period    = 365.0
        phase     = 0.0
        baseline  = 1.0
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ seasonal(t) * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init {
      S = N0 - I0
      I = I0
    }
    simulate { from = 0 'days  to = 365 'days }
  |} in
  match Compiler.compile ~name:"test_seasonal" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    Alcotest.(check int) "one time function" 1 (List.length m.Ir.time_functions);
    let tf = List.hd m.Ir.time_functions in
    Alcotest.(check string) "name is seasonal" "seasonal" tf.Ir.name;
    (match tf.Ir.kind with
     | Ir.Sinusoidal s ->
       (match s.Ir.amplitude with
        | Ir.Const v -> Alcotest.(check (float 1e-9)) "amplitude" 0.3 v
        | _ -> Alcotest.fail "expected Ir.Const for amplitude");
       (match s.Ir.period with
        | Ir.Const v -> Alcotest.(check (float 1e-9)) "period" 365.0 v
        | _ -> Alcotest.fail "expected Ir.Const for period");
       (match s.Ir.baseline with
        | Ir.Const v -> Alcotest.(check (float 1e-9)) "baseline" 1.0 v
        | _ -> Alcotest.fail "expected Ir.Const for baseline")
     | _ -> Alcotest.fail "expected Sinusoidal kind")

(* gh#314: a forcing without `lag` lands `None` on the time_function record. *)
let test_forcing_without_lag_is_none () =
  let src = {|
    compartments { S, I, R }
    parameters {
      gamma : rate
      N0    : count
      I0    : count
    }
    forcing {
      seasonal : sinusoidal 'ratio {
        amplitude = 0.3
        period    = 365.0
        phase     = 0.0
        baseline  = 1.0
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ seasonal(t) * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 365 'days }
  |} in
  let m = compile_expect_ok src in
  let tf = List.hd m.Ir.time_functions in
  Alcotest.(check bool) "no lag ⇒ None" true (tf.Ir.lag = None)

(* gh#314: `lag = 10 'days` lands `Some (duration in model time_unit)` on the
   time_function record. The literal is unit-scaled exactly like `period`, so
   with time_unit = 'days it is a unit literal of value 10.0 and dimension
   T. *)
let test_forcing_with_literal_lag () =
  let src = {|
    compartments { S, I, R }
    parameters {
      gamma : rate
      N0    : count
      I0    : count
    }
    forcing {
      vc : interpolated 'ratio {
        times  = [0.0, 10.0, 20.0]
        values = [1.0, 2.0, 3.0]
        method = linear
        lag    = 10 'days
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ vc(t) * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 365 'days }
  |} in
  let m = compile_expect_ok src in
  let tf = List.hd m.Ir.time_functions in
  (* lag is a time-dimensioned duration; the scalar is in model time units. *)
  let const_of = function
    | Ir.Const v | Ir.UnitLiteral { value = v; _ } -> v
    | _ -> Alcotest.fail "expected a constant (or unit-literal) lag"
  in
  (match tf.Ir.lag with
   | Some e -> Alcotest.(check (float 1e-9)) "lag = 10 days" 10.0 (const_of e)
   | None   -> Alcotest.fail "expected Some lag")

(* gh#314: `lag = n` where n is a parameter lands `Some (Param "n")` — the
   lag-as-parameter case (a primary motivation). *)
let test_forcing_with_param_lag () =
  let src = {|
    compartments { S, I, R }
    parameters {
      gamma : rate
      tau   : duration
      N0    : count
      I0    : count
    }
    forcing {
      vc : interpolated 'ratio {
        times  = [0.0, 10.0, 20.0]
        values = [1.0, 2.0, 3.0]
        method = linear
        lag    = tau
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ vc(t) * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 365 'days }
  |} in
  let m = compile_expect_ok src in
  let tf = List.hd m.Ir.time_functions in
  (match tf.Ir.lag with
   | Some (Ir.Param "tau") -> ()
   | Some _ -> Alcotest.fail "expected lag = Param tau"
   | None   -> Alcotest.fail "expected Some lag")

(* A model whose forcing `vc` has `lag = <lag>`, with [params] and [lets]
   added to its declarations. A lag reads the forcing's past, so a lag that
   can be negative is refused: a negative constant with E424, and any other
   lag not known to be at least 0 with E425. *)
let lag_src ?(params = "") ?(lets = "") lag = Printf.sprintf {|
    compartments { S, I, R }
    parameters {
      gamma : rate
      N0    : count
      I0    : count
      %s
    }
    %s
    forcing {
      vc : interpolated 'ratio {
        times  = [0.0, 10.0, 20.0]
        values = [1.0, 2.0, 3.0]
        method = linear
        lag    = %s
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ vc(t) * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 365 'days }
  |} params lets lag

let test_lag_accepted () =
  List.iter (fun (params, lets, lag) ->
    ignore (compile_expect_ok (lag_src ~params ~lets lag)))
    [ "", "", "0";
      "", "", "0 'days";
      "", "", "4 'years";
      "", "", "10 'days - 3 'days";
      "", "let L = 5 'days", "L";
      "", "let L : duration = 5 'days", "L";
      "tau : duration", "", "tau";
      "tau : positive dim T", "", "tau";
      "tau : real dim T in [0 'days, 30 'days]", "", "tau";
      "tau : duration in [1 'days, 30 'days]", "", "tau";
      "tau : duration", "", "2 * tau + 3 'days";
      "tau : duration", "", "max(tau - 5 'days, 0 'days)";
      "tau : duration", "let L = tau", "L";
      (* A conditional whose branches are both non-negative, whatever its
         condition reads. *)
      "tau : duration", "", "if t > 30 'days then tau else 2 'days";
      (* A power whose base is non-negative. *)
      "tau : duration", "", "(tau / (1 'days)) ^ 2 * 1 'days";
      "", "", "2 ^ 3 * 1 'days" ]

let test_negative_constant_lag_is_e424 () =
  compile_expect_error_code ~code:"E424"
    ~contains:"forcing 'vc': `lag = -5 'days` is negative (-5 days)"
    (lag_src "-5 'days");
  compile_expect_error_code ~code:"E424" ~contains:"reads the forcing's past"
    (lag_src "3 'days - 10 'days");
  (* A constant reached through a `let`, typed or not. *)
  compile_expect_error_code ~code:"E424" ~contains:"`lag = L` is negative"
    (lag_src ~lets:"let L = -1 'weeks" "L");
  compile_expect_error_code ~code:"E424" ~contains:"`lag = L` is negative"
    (lag_src ~lets:"let L : duration = -1 'weeks" "L");
  compile_expect_error_code ~code:"E424" ~contains:"time column of its table"
    (lag_src "-5 'days");
  (* A constant that is not a finite number: NaN and an infinity. *)
  compile_expect_error_code ~code:"E424"
    ~contains:"`lag = 0 'days * (1 / 0)` is not a finite number (nan)"
    (lag_src "0 'days * (1 / 0)");
  compile_expect_error_code ~code:"E424" ~contains:"is not a finite number (nan)"
    (lag_src "sqrt(-1) * 1 'days");
  compile_expect_error_code ~code:"E424" ~contains:"is not a finite number (inf)"
    (lag_src "1 'days / 0")

let test_unbounded_param_lag_is_e425 () =
  compile_expect_error_code ~code:"E425"
    ~contains:"reads parameter 'tau', declared `real` with no lower bound"
    (lag_src ~params:"tau : real dim T" "tau");
  compile_expect_error_code ~code:"E425"
    ~contains:"declare 'tau' `duration`, whose range is [0, ∞), or give it a \
               lower bound of 0 or more: `tau : real dim T in [0 'days, 30 'days]`"
    (lag_src ~params:"tau : real dim T" "tau");
  (* A bounded parameter: the message names its lower bound, never "no lower
     bound", and the hint keeps its kind and upper bound. *)
  compile_expect_error_code ~code:"E425"
    ~contains:"declared `duration` with the lower bound -3 'days, below 0"
    (lag_src ~params:"tau : duration in [-3 'days, 5 'days]" "tau");
  compile_expect_error_code ~code:"E425"
    ~contains:"`tau : duration in [0 'days, 5 'days]`"
    (lag_src ~params:"tau : duration in [-3 'days, 5 'days]" "tau");
  compile_expect_error_code ~code:"E425"
    ~contains:"declared `real` with the lower bound -3 'days, below 0"
    (lag_src ~params:"tau : real dim T in [-3 'days, 5 'days]" "tau");
  compile_expect_error_code ~code:"E425"
    ~contains:"`tau : real dim T in [0 'days, 5 'days]`"
    (lag_src ~params:"tau : real dim T in [-3 'days, 5 'days]" "tau");
  compile_expect_error_code ~code:"E425"
    ~contains:"`tau : positive dim T in [0 'days, 8 'days]`"
    (lag_src ~params:"tau : positive dim T in [-2 'days, 8 'days]" "tau");
  compile_expect_error_code ~code:"E425" ~contains:"declared `instant`"
    (lag_src ~params:"tau : instant" "tau")

let test_unsigned_lag_expression_is_e425 () =
  compile_expect_error_code ~code:"E425"
    ~contains:"cannot establish that `lag = tau - 2 'days` is zero or more: \
               the expression subtracts one term from another"
    (lag_src ~params:"tau : duration" "tau - 2 'days");
  compile_expect_error_code ~code:"E425"
    ~contains:"combines a parameter with the negative constant -1"
    (lag_src ~params:"tau : duration" "-1 * tau");
  compile_expect_error_code ~code:"E425"
    ~contains:"reads parameter 'tau'"
    (lag_src ~params:"tau : real dim T" "2 * tau");
  (* A conditional with a branch that can be negative. *)
  compile_expect_error_code ~code:"E425"
    ~contains:"reads parameter 'tau'"
    (lag_src ~params:"tau : real dim T" "if t > 30 'days then tau else 2 'days");
  compile_expect_error_code ~code:"E425"
    ~contains:"combines a parameter with the negative constant -2"
    (lag_src ~params:"tau : duration" "if t > 30 'days then tau else -2 'days");
  (* A power whose base can be negative, and a `mod`, which is not
     analysed. *)
  compile_expect_error_code ~code:"E425" ~contains:"reads parameter 'tau'"
    (lag_src ~params:"tau : real dim T" "(tau / (1 'days)) ^ 2 * 1 'days");
  compile_expect_error_code ~code:"E425" ~contains:"takes a `mod`"
    (lag_src ~params:"tau : duration" "mod(tau, 7 'days)")

(* An indexed forcing family whose lag reads an indexed parameter is
   reported once, naming the declarations rather than the expanded cells. *)
let test_indexed_lag_is_e425_once () =
  let src family_kind = Printf.sprintf {|
    dimensions { patch = [a, b] }
    compartments { S, I, R }
    stratify(by = patch)
    parameters {
      gamma : rate
      tau[patch] : %s
    }
    forcing {
      vc[p in patch] : interpolated 'ratio {
        times  = [0.0, 10.0, 20.0]
        values = [1.0, 2.0, 3.0]
        method = linear
        lag    = tau[p]
      }
    }
    transitions {
      infection[p in patch] : S[p] --> I[p] @ vc[p] * S[p] * I[p] / (S[p] + I[p] + R[p])
      recovery[p in patch]  : I[p] --> R[p] @ gamma * I[p]
    }
    init {
      S[a] = 990
      S[b] = 990
      I[a] = 10
      I[b] = 10
    }
    simulate { from = 0 'days  to = 365 'days }
  |} family_kind in
  ignore (compile_expect_ok (src "duration"));
  compile_expect_error_code ~code:"E425"
    ~contains:"forcing 'vc': `lag = tau[p]` reads parameter 'tau'"
    (src "real dim T");
  match compile_errors (src "real dim T") with
  | Ok _ -> Alcotest.fail "expected E425"
  | Error e ->
    let needle = "\"code\":\"E425\"" in
    let k = String.length needle in
    let rec count i acc =
      if i + k > String.length e then acc
      else if String.sub e i k = needle then count (i + k) (acc + 1)
      else count (i + 1) acc in
    let n = count 0 0 in
    Alcotest.(check int) "one E425 for the family" 1 n

let rec expr_contains_time_func name = function
  | Ir.TimeFunc n        -> n = name
  | Ir.BinOp b           -> expr_contains_time_func name b.Ir.left
                          || expr_contains_time_func name b.Ir.right
  | Ir.UnOp u            -> expr_contains_time_func name u.Ir.arg
  | Ir.Cond c            -> expr_contains_time_func name c.Ir.pred
                          || expr_contains_time_func name c.Ir.then_
                          || expr_contains_time_func name c.Ir.else_
  | _                    -> false

let test_time_func_in_rate () =
  let src = {|
    compartments { S, I, R }
    parameters {
      gamma : rate
      N0    : count
      I0    : count
    }
    forcing {
      seasonal : sinusoidal 'ratio {
        amplitude = 0.3
        period    = 365.0
        phase     = 0.0
        baseline  = 1.0
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ seasonal(t) * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init {
      S = N0 - I0
      I = I0
    }
    simulate { from = 0 'days  to = 365 'days }
  |} in
  match Compiler.compile ~name:"test_seasonal_rate" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let infection = List.find (fun (t : Ir.transition) -> t.Ir.name = "infection") m.Ir.transitions in
    if not (expr_contains_time_func "seasonal" infection.Ir.rate) then
      Alcotest.fail "infection rate should contain Ir.TimeFunc \"seasonal\", got Const 0.0"

(* ── read tests ──────────────────────────────────────────────────────────────

   These tests write temporary TSV files to a temp directory, compile a model
   that references them via read(), and assert the expected IR.
   The ~filename argument ensures source_dir is set to the temp directory so
   relative paths in the model source resolve correctly.                      *)

let write_tmp_file dir name content =
  let path = Filename.concat dir name in
  let oc = open_out path in
  output_string oc content;
  close_out oc;
  path

let test_read_long_1d () =
  let dir = Filename.get_temp_dir_name () in
  let _tsv_path = write_tmp_file dir "test_rates.tsv" "grp\trates\na\t0.5\nb\t1.5\nc\t2.5\n" in
  let src = {|
    dimensions { grp = [a, b, c] }
    compartments { S, I }
    stratify(by = grp)
    parameters { gamma : rate }
    tables {
      rates[grp] : rate 'per_day = read("test_rates.tsv")
    }
    transitions {
      recovery[g in grp] : I[g] --> S[g] @ rates[g] * I[g]
    }
    simulate { from = 0  to = 10 }
  |} in
  (* Use the temp dir as the source file directory *)
  let fake_src_file = Filename.concat dir "model.camdl" in
  match Compiler.compile ~name:"test_rl1d" ~filename:fake_src_file src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (match List.find_opt (fun (t : Ir.table) -> t.Ir.name = "rates") m.Ir.tables with
     | None -> Alcotest.fail "table 'rates' not found"
     | Some tbl ->
       let values = match tbl.Ir.values with
         | Ir.Scalars vs -> vs
         | Ir.Lists _ -> Alcotest.fail "expected Scalars table, got Lists"
         | Ir.External _ -> Alcotest.fail "expected Scalars table, got External"
       in
       Alcotest.(check int) "three values" 3 (List.length values);
       let vals = List.map (function
         | Ir.Const f -> f
         | _ -> Alcotest.fail "expected Ir.Const"
       ) values in
       Alcotest.(check (list (float 1e-9))) "values match TSV" [0.5; 1.5; 2.5] vals)

let test_read_long_defines () =
  (* Test that dimensions { grp = read(...) } derives levels from the data file *)
  let dir = Filename.get_temp_dir_name () in
  let _tsv_path = write_tmp_file dir "test_pop.tsv" "grp\tpop\nalpha\t1000.0\nbeta\t2000.0\n" in
  let src = {|
    dimensions { grp = read("test_pop.tsv", column = "grp") }
    compartments { S, I }
    parameters { beta : rate }
    stratify(by = grp)
    tables {
      pop[grp] : count = read("test_pop.tsv")
    }
    transitions {
      infection[g in grp] : S[g] --> I[g] @ beta * S[g] * I[g]
    }
    simulate { from = 0  to = 10 }
  |} in
  let fake_src_file = Filename.concat dir "model.camdl" in
  match Compiler.compile ~name:"test_rl_defines" ~filename:fake_src_file src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (* The expanded compartments should include S_alpha, S_beta, I_alpha, I_beta *)
    let comp_names = List.map (fun (c : Ir.compartment) -> c.Ir.name) m.Ir.compartments in
    List.iter (fun expected ->
      if not (List.mem expected comp_names) then
        Alcotest.failf "compartment %s not found; got: %s"
          expected (String.concat ", " comp_names)
    ) ["S_alpha"; "S_beta"; "I_alpha"; "I_beta"]

let test_read_long_missing_file () =
  (* Test at expander level: parse the AST manually, then call expand_detail
     with source_dir set, and inspect ctx.diags for the expected error. *)
  let dir = Filename.get_temp_dir_name () in
  let src = {|
    dimensions { grp = [a, b] }
    compartments { S }
    stratify(by = grp)
    tables {
      rates[grp] : rate 'per_day = read("nonexistent_xyz_12345.tsv")
    }
    simulate { from = 0  to = 10 }
  |} in
  let lexbuf = Lexing.from_string src in
  let decls =
    try Parser.file Lexer.token lexbuf
    with _ -> Alcotest.fail "parse failed"
  in
  let (_model, ctx, _summary) =
    Expander.expand_detail ~source_dir:dir "test_missing" decls
  in
  (* There should be at least one error containing the missing filename *)
  let errors = ctx.diags.Diagnostics.diags
    |> List.filter (fun d -> d.Diagnostics.severity = Diagnostics.Error)
  in
  Alcotest.(check bool) "at least one error" true (errors <> []);
  let found_filename = List.exists (fun d ->
    let msg = d.Diagnostics.message in
    let contains s sub =
      let ls = String.length s and lb = String.length sub in
      if lb > ls then false
      else begin
        let found = ref false in
        for i = 0 to ls - lb do
          if String.sub s i lb = sub then found := true
        done;
        !found
      end
    in
    contains msg "nonexistent_xyz_12345.tsv"
  ) errors in
  Alcotest.(check bool) "error message contains filename" true found_filename

let test_read_header_reordered () =
  (* Columns are matched by header name regardless of column order. *)
  let dir = Filename.get_temp_dir_name () in
  (* File has columns 'sex' then 'age' while model declares mx[age, sex]. *)
  let _tsv = write_tmp_file dir "test_reorder.tsv"
    "sex\tage\tmx\nm\tyoung\t1.0\nm\told\t2.0\nf\tyoung\t3.0\nf\told\t4.0\n" in
  let src = {|
    dimensions { age = [young, old]  sex = [m, f] }
    compartments { S }
    stratify(by = age)
    stratify(by = sex)
    tables {
      mx[age, sex] : positive = read("test_reorder.tsv")
    }
    simulate { from = 0  to = 10 }
  |} in
  let fake_src_file = Filename.concat dir "model.camdl" in
  let m = match Compiler.compile ~name:"test_reorder" ~filename:fake_src_file src with
    | Ok m -> m
    | Error e -> Alcotest.failf "reordered columns must compile by header name: %s" e
  in
  let tbl = List.find (fun (t : Ir.table) -> t.Ir.name = "mx") m.Ir.tables in
  (* Row-major over (age=[young,old], sex=[m,f]): (young,m)=1, (young,f)=3, (old,m)=2, (old,f)=4 *)
  assert_inline_const ~epsilon:1e-12 tbl 0 1.0;
  assert_inline_const ~epsilon:1e-12 tbl 1 3.0;
  assert_inline_const ~epsilon:1e-12 tbl 2 2.0;
  assert_inline_const ~epsilon:1e-12 tbl 3 4.0

let test_read_header_mismatch () =
  (* Header names don't match axis label / table name → E383 *)
  let dir = Filename.get_temp_dir_name () in
  let _tsv = write_tmp_file dir "test_mismatch.tsv"
    "zone\tvalue\na\t1.0\nb\t2.0\n" in
  let src = {|
    dimensions { patch = [a, b] }
    compartments { S }
    stratify(by = patch)
    tables {
      pop[patch] : count = read("test_mismatch.tsv")
    }
    simulate { from = 0  to = 10 }
  |} in
  let fake_src_file = Filename.concat dir "model.camdl" in
  let lexbuf = Lexing.from_string src in
  let decls = try Parser.file Lexer.token lexbuf
              with _ -> Alcotest.fail "parse failed" in
  let (_model, ctx, _summary) =
    Expander.expand_detail ~source_dir:(Filename.dirname fake_src_file)
      "test_mismatch" decls
  in
  let errors = ctx.diags.Diagnostics.diags
    |> List.filter (fun d -> d.Diagnostics.severity = Diagnostics.Error) in
  let found_e383 = List.exists (fun d -> d.Diagnostics.code = "E383") errors in
  Alcotest.(check bool) "E383 emitted for mismatched header column names" true found_e383

(* ── Indexed parameter tests ─────────────────────────────────────────────────
   These tests verify that indexed parameter declarations like `R0[patch]` are
   expanded to scalar IR parameters, resolved correctly in rate expressions, and
   emit W103 warnings when let bindings shadow stratum values.               ── *)

let test_indexed_param_scalar_expansion () =
  let src = {|
    dimensions { patch = [a, b] }
    compartments { S, I }
    stratify(by = patch)
    parameters {
      R0[patch] : positive
      gamma     : rate
    }
    transitions {
      recovery[p in patch] : I[p] --> S[p] @ gamma * I[p]
    }
    simulate { from = 0  to = 10 }
  |} in
  match Compiler.compile ~name:"test_idx_scalar" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let param_names = List.map (fun (p : Ir.parameter) -> p.Ir.name) m.Ir.parameters in
    List.iter (fun expected ->
      if not (List.mem expected param_names) then
        Alcotest.failf "expected param '%s' not found; got: %s"
          expected (String.concat ", " param_names)
    ) ["R0_a"; "R0_b"; "gamma"];
    (* Values are None — must be supplied externally *)
    let r0_a = List.find (fun (p : Ir.parameter) -> p.Ir.name = "R0_a") m.Ir.parameters in
    Alcotest.(check bool) "R0_a value is None" true ((Ir.param_concrete_value r0_a) = None);
    let gamma_p = List.find (fun (p : Ir.parameter) -> p.Ir.name = "gamma") m.Ir.parameters in
    Alcotest.(check bool) "gamma value is None" true ((Ir.param_concrete_value gamma_p) = None)

let test_indexed_param_variable_index () =
  let src = {|
    dimensions { patch = [a, b] }
    compartments { S, I }
    stratify(by = patch)
    parameters {
      R0[patch] : positive
      gamma     : rate
    }
    let beta[p in patch] = R0[p] * gamma
    transitions {
      infection[p in patch] : S[p] --> I[p] @ beta[p] * S[p] * I[p]
      recovery[p in patch]  : I[p] --> S[p] @ gamma * I[p]
    }
    simulate { from = 0  to = 10 }
  |} in
  match Compiler.compile ~name:"test_idx_var" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (* infection_a rate should contain Ir.Param "R0_a", infection_b "R0_b" *)
    let infection_a = find_transition m "infection_a" in
    let rec contains_param name = function
      | Ir.Param n -> n = name
      | Ir.BinOp b -> contains_param name b.Ir.left || contains_param name b.Ir.right
      | Ir.UnOp u  -> contains_param name u.Ir.arg
      | Ir.Cond c  -> contains_param name c.Ir.pred
                   || contains_param name c.Ir.then_
                   || contains_param name c.Ir.else_
      | _ -> false
    in
    Alcotest.(check bool) "infection_a rate has R0_a" true
      (contains_param "R0_a" (tr_rate infection_a));
    let infection_b = find_transition m "infection_b" in
    Alcotest.(check bool) "infection_b rate has R0_b" true
      (contains_param "R0_b" (tr_rate infection_b))

(* ── Multi-index parameters (mu[village, season]) ──────────────────────────
   Indexed param declarations accept N dimensions, expanding to one scalar
   param per cell of the cartesian product. These pin the declaration, its use
   in an observation, and its guards (E330 unknown/empty dim, E331 dup, E299
   arity). *)

let test_multi_index_param_expansion () =
  let src = {|
    dimensions { village = [kwaru, ajura]  season = [wet, dry] }
    compartments { }
    stratify(by = village)
    stratify(by = season)
    parameters { mu[village, season] : positive dim 1 in [0.1, 5.0] }
    simulate { from = 0  to = 10 }
  |} in
  let m = compile_expect_ok src in
  let names = List.map (fun (p : Ir.parameter) -> p.Ir.name) m.Ir.parameters in
  List.iter (fun expected ->
    if not (List.mem expected names) then
      Alcotest.failf "expected cell '%s'; got: %s" expected (String.concat ", " names))
    ["mu_kwaru_wet"; "mu_kwaru_dry"; "mu_ajura_wet"; "mu_ajura_dry"];
  Alcotest.(check int) "exactly 4 cells" 4 (List.length names)

let test_multi_index_param_3dim () =
  let src = {|
    dimensions { village = [kwaru, ajura]  season = [wet, dry]  species = [gam, fun_] }
    compartments { }
    stratify(by = village)
    stratify(by = season)
    stratify(by = species)
    parameters { m[village, season, species] : positive dim 1 in [0.1, 5.0] }
    simulate { from = 0  to = 10 }
  |} in
  let m = compile_expect_ok src in
  let names = List.map (fun (p : Ir.parameter) -> p.Ir.name) m.Ir.parameters in
  Alcotest.(check int) "2x2x2 = 8 cells" 8 (List.length names);
  List.iter (fun expected ->
    if not (List.mem expected names) then
      Alcotest.failf "expected cell '%s'; got: %s" expected (String.concat ", " names))
    ["m_kwaru_wet_gam"; "m_ajura_dry_fun_"]

let test_multi_index_param_use () =
  let src = {|
    dimensions { village = [kwaru, ajura]  season = [wet, dry] }
    compartments { }
    stratify(by = village)
    stratify(by = season)
    parameters {
      mu[village, season] : positive dim 1 in [0.1, 5.0]
      b[village]          : positive dim 1 in [0.1, 5.0]
    }
    let C[v in village, s in season] = mu[v,s] * b[v]
    observations {
      parity[v in village, s in season] {
        columns { time : time, village : dim, season : dim, n_parous : count, n_dissected : count }
        projected = min(max(C[v,s], 1e-4), 1.0 - 1e-4)
        n_parous ~ binomial(n = n_dissected, p = projected)
      }
    }
    simulate { from = 0  to = 10 }
  |} in
  (* compiles: mu[v,s] resolves to the right cell, obs matches village+season *)
  let _ = compile_expect_ok src in ()

let test_multi_index_dup_dim_e331 () =
  compile_expect_error_code ~code:"E331" ~contains:"repeats a dimension" {|
    dimensions { village = [kwaru, ajura] }
    compartments { }
    stratify(by = village)
    parameters { mu[village, village] : positive dim 1 in [0.1, 5.0] }
    simulate { from = 0  to = 10 }
  |}

let test_multi_index_unknown_dim_e330 () =
  compile_expect_error_code ~code:"E330" ~contains:"unknown dimension" {|
    dimensions { village = [kwaru, ajura] }
    compartments { }
    stratify(by = village)
    parameters { mu[village, nonesuch] : positive dim 1 in [0.1, 5.0] }
    simulate { from = 0  to = 10 }
  |}

let test_multi_index_empty_dim_e330 () =
  compile_expect_error_code ~code:"E330" ~contains:"no levels" {|
    dimensions { village = [kwaru, ajura]  empty = [] }
    compartments { }
    stratify(by = village)
    stratify(by = empty)
    parameters { mu[village, empty] : positive dim 1 in [0.1, 5.0] }
    simulate { from = 0  to = 10 }
  |}

let test_multi_index_use_arity_e299 () =
  (* `mu[v]` under-indexes a 2-D param; the arity check fires when the value is
     resolved, so the projection must actually use it. *)
  compile_expect_error_code ~code:"E299" ~contains:"expects 2 indices" {|
    dimensions { village = [kwaru, ajura]  season = [wet, dry] }
    compartments { }
    stratify(by = village)
    stratify(by = season)
    parameters { mu[village, season] : positive dim 1 in [0.1, 5.0] }
    let C[v in village] = mu[v]
    observations {
      obs[v in village] {
        columns { time : time, village : dim, y : count, n : count }
        projected = min(max(C[v], 1e-4), 1.0 - 1e-4)
        y ~ binomial(n = n, p = projected)
      }
    }
    simulate { from = 0  to = 10 }
  |}

let test_indexed_param_literal_index () =
  let src = {|
    dimensions { patch = [kano, lagos] }
    compartments { S, I }
    stratify(by = patch)
    parameters {
      R0[patch] : positive
      gamma     : rate
    }
    transitions {
      infection_kano : S[kano] --> I[kano] @ R0[kano] * gamma * S[kano] * I[kano]
    }
    simulate { from = 0  to = 10 }
  |} in
  match Compiler.compile ~name:"test_idx_lit" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let tr = find_transition m "infection_kano" in
    let rec contains_param name = function
      | Ir.Param n -> n = name
      | Ir.BinOp b -> contains_param name b.Ir.left || contains_param name b.Ir.right
      | _ -> false
    in
    Alcotest.(check bool) "infection_kano rate has R0_kano" true
      (contains_param "R0_kano" (tr_rate tr))

let test_indexed_param_no_default () =
  let src = {|
    dimensions { patch = [x, y] }
    compartments { S, I }
    stratify(by = patch)
    parameters {
      z[patch] : real
      gamma    : rate
    }
    transitions {
      recovery[p in patch] : I[p] --> S[p] @ gamma * I[p]
    }
    simulate { from = 0  to = 10 }
  |} in
  match Compiler.compile ~name:"test_idx_nodef" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let find_param pname =
      match List.find_opt (fun (p : Ir.parameter) -> p.Ir.name = pname) m.Ir.parameters with
      | None -> Alcotest.failf "param %s not found" pname
      | Some p -> p
    in
    Alcotest.(check bool) "z_x value is None" true ((Ir.param_concrete_value (find_param "z_x")) = None);
    Alcotest.(check bool) "z_y value is None" true ((Ir.param_concrete_value (find_param "z_y")) = None)

let test_indexed_param_bad_index () =
  let src = {|
    dimensions { patch = [urban, rural] }
    compartments { S, I }
    stratify(by = patch)
    parameters {
      R0[patch] : positive
      gamma     : rate
    }
    transitions {
      infection : S[urban] --> I[urban] @ R0[unknown_place] * gamma * S[urban] * I[urban]
    }
    simulate { from = 0  to = 10 }
  |} in
  compile_expect_error_code ~code:"E263"
    ~contains:"'unknown_place' is not a level of dimension 'patch'" src

let test_indexed_param_shadow_warning () =
  (* 'kano' is both a let binding and a stratum value → W103 *)
  let src = {|
    dimensions { patch = [kano, lagos] }
    compartments { S, I }
    stratify(by = patch)
    parameters {
      R0[patch] : positive
      gamma     : rate
    }
    let kano = 1.0
    transitions {
      recovery[p in patch] : I[p] --> S[p] @ gamma * I[p]
    }
    simulate { from = 0  to = 10 }
  |} in
  let lexbuf = Lexing.from_string src in
  let decls =
    try Parser.file Lexer.token lexbuf
    with _ -> Alcotest.fail "parse failed"
  in
  let (_model, ctx, _summary) = Expander.expand_detail "test_shadow" decls in
  let warnings = ctx.diags.Diagnostics.diags
    |> List.filter (fun d -> d.Diagnostics.severity = Diagnostics.Warning)
  in
  let found_w103 = List.exists (fun d ->
    d.Diagnostics.code = "W103"
  ) warnings in
  Alcotest.(check bool) "W103 warning for shadowing" true found_w103

(* ── Parameter bounds tests ───────────────────────────────────────────────── *)

let test_scalar_bounds () =
  let src = {|
    compartments { S, I }
    parameters {
      R0 : positive in [1.0, 20.0]
      gamma : rate
    }
    transitions {
      recovery : I --> S @ gamma * I
    }
    simulate { from = 0  to = 10 }
  |} in
  match Compiler.compile ~name:"test_scalar_bounds" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let r0 = List.find (fun (p : Ir.parameter) -> p.Ir.name = "R0") m.Ir.parameters in
    Alcotest.(check bool) "R0 bounds present" true ((Ir.param_bounds r0) <> None);
    (match (Ir.param_bounds r0) with
     | Some (lo, hi) ->
       Alcotest.(check (float 1e-12)) "R0 lo = 1.0"  1.0  lo;
       Alcotest.(check (float 1e-12)) "R0 hi = 20.0" 20.0 hi
     | None -> Alcotest.fail "expected bounds");
    let gamma_p = List.find (fun (p : Ir.parameter) -> p.Ir.name = "gamma") m.Ir.parameters in
    Alcotest.(check bool) "gamma bounds is None" true ((Ir.param_bounds gamma_p) = None)

let test_indexed_bounds () =
  let src = {|
    dimensions { patch = [urban, rural] }
    compartments { S, I }
    stratify(by = patch)
    parameters {
      R0[patch] : positive in [1.0, 10.0]
      gamma     : rate
    }
    transitions {
      recovery[p in patch] : I[p] --> S[p] @ gamma * I[p]
    }
    simulate { from = 0  to = 10 }
  |} in
  match Compiler.compile ~name:"test_indexed_bounds" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    List.iter (fun pname ->
      let p = List.find (fun (p : Ir.parameter) -> p.Ir.name = pname) m.Ir.parameters in
      Alcotest.(check bool) (pname ^ " bounds present") true ((Ir.param_bounds p) <> None);
      match (Ir.param_bounds p) with
      | Some (lo, hi) ->
        Alcotest.(check (float 1e-12)) (pname ^ " lo = 1.0")  1.0  lo;
        Alcotest.(check (float 1e-12)) (pname ^ " hi = 10.0") 10.0 hi
      | None -> Alcotest.failf "%s bounds expected" pname
    ) ["R0_urban"; "R0_rural"]

(* ── Shaped let bindings ─────────────────────────────────────────────────────
   let B : sex × sex = [[0.0, beta_mf], [beta_fm, 0.0]]
   B[female, male] → Param "beta_mf"  (row-major: 0*2+1 = 1)
   B[female,female]→ Const 0.0        (row-major: 0*2+0 = 0)
   B[male,  male]  → Const 0.0        (row-major: 1*2+1 = 3)              ── *)

let test_shaped_let () =
  let src = {|
    dimensions { sex = [female, male] }
    compartments { S, I }
    stratify(by = sex)
    parameters {
      gamma    : rate
      beta_mf  : rate
      beta_fm  : rate
    }
    let B : sex × sex = [[0.0, beta_mf], [beta_fm, 0.0]]
    transitions {
      inf_ff[a in sex] : S[a] --> I[a]
        @ B[female, female] * S[a] * I[a]
      inf_fm[a in sex] : S[a] --> I[a]
        @ B[female, male]   * S[a] * I[a]
      inf_mm[a in sex] : S[a] --> I[a]
        @ B[male,   male]   * S[a] * I[a]
    }
    simulate { from = 0  to = 10 }
  |} in
  match Compiler.compile ~name:"test_shaped_let" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let find_tr name =
      match List.find_opt (fun (t : Ir.transition) -> t.Ir.name = name) m.Ir.transitions with
      | None -> Alcotest.failf "transition %s not found" name
      | Some t -> t
    in
    let rec has_param pname = function
      | Ir.Param n -> n = pname
      | Ir.BinOp b -> has_param pname b.Ir.left || has_param pname b.Ir.right
      | Ir.UnOp u  -> has_param pname u.Ir.arg
      | Ir.Cond c  -> has_param pname c.Ir.pred
                   || has_param pname c.Ir.then_
                   || has_param pname c.Ir.else_
      | _ -> false
    in
    let rec has_const f = function
      | Ir.Const v -> v = f
      | Ir.BinOp b -> has_const f b.Ir.left || has_const f b.Ir.right
      | _ -> false
    in
    (* inf_fm_female: B[female,male]=beta_mf (index 1) *)
    let inf_fm_f = find_tr "inf_fm_female" in
    Alcotest.(check bool) "B[female,male] → beta_mf" true
      (has_param "beta_mf" inf_fm_f.Ir.rate);
    (* inf_ff_female: B[female,female]=0.0 (index 0) *)
    let inf_ff_f = find_tr "inf_ff_female" in
    Alcotest.(check bool) "B[female,female] → 0.0" true
      (has_const 0.0 inf_ff_f.Ir.rate);
    (* inf_mm_male: B[male,male]=0.0 (index 3) *)
    let inf_mm_m = find_tr "inf_mm_male" in
    Alcotest.(check bool) "B[male,male] → 0.0" true
      (has_const 0.0 inf_mm_m.Ir.rate)

(* ── E217: where guard compile-time check ────────────────────────────────────
   A where guard must only reference dimension level names or loop variables.
   Referencing a parameter or compartment name emits E217.                  ── *)

let test_where_param_in_guard () =
  (* 'gamma' is a parameter — must not appear in a where guard *)
  let src = {|
    dimensions { patch = [urban, rural] }
    compartments { S, I }
    stratify(by = patch)
    parameters { gamma : rate }
    transitions {
      recovery[p in patch] : I[p] --> S[p] @ gamma * I[p]
        where p == gamma
    }
    simulate { from = 0  to = 10 }
  |} in
  let lexbuf = Lexing.from_string src in
  let decls = try Parser.file Lexer.token lexbuf
              with _ -> Alcotest.fail "parse failed" in
  let (_model, ctx, _summary) = Expander.expand_detail "test_where_param" decls in
  let errors = ctx.diags.Diagnostics.diags
    |> List.filter (fun d -> d.Diagnostics.severity = Diagnostics.Error) in
  let found_e217 = List.exists (fun d -> d.Diagnostics.code = "E217") errors in
  Alcotest.(check bool) "E217 emitted for param in where guard" true found_e217

let unknown_guard_name_src guard = Printf.sprintf {|
time_unit = 'days
dimensions { age = [child, adult] }
compartments { S, I, R }
stratify(by = age)
parameters { beta : rate  gamma : rate  I0 : count }
let N = sum(a in age, S[a] + I[a] + R[a])
transitions {
  infection[a in age, b in age] : S[a] --> I[a]  @ beta * S[a] * I[b] / N where %s
  recovery[a in age]  : I[a] --> R[a]  @ gamma * I[a]
}
init {
  S[a in age] = 500 - I0
  I[a in age] = I0
}
simulate { from = 0 'days to = 80 'days }
|} guard

let test_where_unknown_name_in_guard () =
  (* A misspelled level is compared as a string that equals no level, so
     `b != adlut` kept all four instances and `a == chld` kept none, with no
     error. The correctly spelled guard still compiles. *)
  compile_expect_error_code ~code:"E217" ~contains:"adlut"
    (unknown_guard_name_src "b != adlut");
  compile_expect_error_code ~code:"E217" ~contains:"chld"
    (unknown_guard_name_src "a == chld");
  let m = compile_expect_ok (unknown_guard_name_src "b != adult") in
  Alcotest.(check int) "b != adult keeps the two instances with b = child" 2
    (List.length (List.filter (fun (t : Ir.transition) ->
       String.length t.Ir.name >= 9 && String.sub t.Ir.name 0 9 = "infection")
       m.Ir.transitions))

let test_sum_predicate_unknown_name () =
  compile_expect_error_code ~code:"E217" ~contains:"adlut" {|
time_unit = 'days
dimensions { age = [child, adult] }
compartments { S, I, R }
stratify(by = age)
parameters { beta : rate  gamma : rate  I0 : count }
let N = sum(a in age, S[a] + I[a] + R[a])
transitions {
  infection[a in age] : S[a] --> I[a]  @ beta * S[a] * sum(b in age where b != adlut, I[b]) / N
  recovery[a in age]  : I[a] --> R[a]  @ gamma * I[a]
}
init {
  S[a in age] = 500 - I0
  I[a in age] = I0
}
simulate { from = 0 'days to = 80 'days }
|}

let test_where_compartment_in_guard () =
  (* 'S' is a compartment — must not appear in a where guard *)
  let src = {|
    dimensions { patch = [urban, rural] }
    compartments { S, I }
    stratify(by = patch)
    parameters { gamma : rate }
    transitions {
      recovery[p in patch] : I[p] --> S[p] @ gamma * I[p]
        where p == S
    }
    simulate { from = 0  to = 10 }
  |} in
  let lexbuf = Lexing.from_string src in
  let decls = try Parser.file Lexer.token lexbuf
              with _ -> Alcotest.fail "parse failed" in
  let (_model, ctx, _summary) = Expander.expand_detail "test_where_comp" decls in
  let errors = ctx.diags.Diagnostics.diags
    |> List.filter (fun d -> d.Diagnostics.severity = Diagnostics.Error) in
  let found_e217 = List.exists (fun d -> d.Diagnostics.code = "E217") errors in
  Alcotest.(check bool) "E217 emitted for compartment in where guard" true found_e217

(* gh#462: events and reactive policies share the intervention guard grammar,
   so they must share its E217 validation. Without it a guard silently expands
   the wrong support set: `p != keep` is vacuously true unless a dimension level
   is literally named `keep`. *)

let expand_errors ~name src =
  let lexbuf = Lexing.from_string src in
  let decls = try Parser.file Lexer.token lexbuf
              with _ -> Alcotest.fail "parse failed" in
  let (_model, ctx, _summary) = Expander.expand_detail name decls in
  ctx.diags.Diagnostics.diags
  |> List.filter (fun d -> d.Diagnostics.severity = Diagnostics.Error)

let test_where_param_in_event_guard () =
  (* 'keep' is a parameter — must not appear in an events {} where guard *)
  let src = {|
    time_unit = 'days
    dimensions { patch = [north, south] }
    compartments { S, I }
    stratify(by = patch)
    parameters { beta : rate  keep : probability }
    transitions {}
    events {
      seed[p in patch] : transfer(count = 1, from = S[p], to = I[p])
        at [1] where p != keep
    }
    init { S[p in patch] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  let errors = expand_errors ~name:"test_where_event_param" src in
  let found_e217 = List.exists (fun d -> d.Diagnostics.code = "E217") errors in
  Alcotest.(check bool) "E217 emitted for param in event where guard" true found_e217

let test_where_compartment_in_event_guard () =
  (* 'I' is a compartment — must not appear in an events {} where guard *)
  let src = {|
    time_unit = 'days
    dimensions { patch = [north, south] }
    compartments { S, I }
    stratify(by = patch)
    parameters { beta : rate }
    transitions {}
    events {
      seed[p in patch] : transfer(count = 1, from = S[p], to = I[p])
        at [1] where p != I
    }
    init { S[p in patch] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  let errors = expand_errors ~name:"test_where_event_comp" src in
  let found_e217 = List.exists (fun d -> d.Diagnostics.code = "E217") errors in
  Alcotest.(check bool) "E217 emitted for compartment in event where guard" true found_e217

let test_where_param_in_reactive_guard () =
  (* 'cov' is a parameter — must not appear in a reactive policy where guard *)
  let src = {|
    time_unit = 'days
    dimensions { patch = [north, south] }
    compartments { S, I, V }
    stratify(by = patch)
    parameters { beta : rate  cov : probability }
    let N[p in patch] = S[p] + I[p] + V[p]
    transitions {
      infection[p in patch] : S[p] --> I[p] @ beta * S[p] * I[p] / N[p]
    }
    observations {
      weekly[p in patch] {
        columns       { time : time, patch : dim, weekly : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection[p])
        emit_schedule = every 7 'days
        weekly        ~ poisson(rate = projected)
      }
    }
    reactive_interventions {
      sia[p in patch] : when observed(weekly[p]) >= 2 {
        action = transfer(fraction = cov, from = S[p], to = V[p])
      } where p != cov
    }
    init { S[p in patch] = 100  I[p in patch] = 1 }
    simulate { from = 0 'days to = 60 'days }
  |} in
  let errors = expand_errors ~name:"test_where_reactive_param" src in
  let found_e217 = List.exists (fun d -> d.Diagnostics.code = "E217") errors in
  Alcotest.(check bool) "E217 emitted for param in reactive where guard" true found_e217

let test_where_event_guard_still_filters () =
  (* Positive control: a legitimate event guard must keep filtering by level.
     Guards E217 does not fire on must survive the validation. *)
  let src = {|
    time_unit = 'days
    dimensions { patch = [north, south] }
    compartments { S, I }
    stratify(by = patch)
    parameters { beta : rate }
    transitions {}
    events {
      seed[p in patch] : transfer(count = 1, from = S[p], to = I[p])
        at [1] where p == north
    }
    init { S[p in patch] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  match Compiler.compile ~name:"test_event_guard_filters" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let names = List.map (fun (iv : Ir.intervention) -> iv.Ir.name) m.Ir.interventions in
    Alcotest.(check bool) "seed_north kept"    true  (List.mem "seed_north" names);
    Alcotest.(check bool) "seed_south dropped" false (List.mem "seed_south" names)

let test_where_ivguard_filters () =
  (* ivguard where p == urban should skip rural intervention *)
  let src = {|
    dimensions { patch = [urban, rural] }
    compartments { S, V, I }
    stratify(by = patch)
    parameters { vacc_frac : positive }
    transitions {
      infection[p in patch] : S[p] --> I[p] @ S[p] * I[p]
    }
    interventions {
      vacc[p in patch] : transfer(fraction = vacc_frac, from = S[p], to = V[p]) at [30]
        where p == urban
    }
    simulate { from = 0  to = 100 }
  |} in
  match Compiler.compile ~name:"test_ivguard" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (* Only vacc_urban should be emitted; vacc_rural filtered out *)
    let iv_names = List.map (fun (iv : Ir.intervention) -> iv.Ir.name) m.Ir.interventions in
    Alcotest.(check bool) "vacc_urban present" true (List.mem "vacc_urban" iv_names);
    Alcotest.(check bool) "vacc_rural absent" true (not (List.mem "vacc_rural" iv_names))

(* ── Bare function name in rate resolves to Ir.TimeFunc ──────────────────────
   Using `seasonal` without parens in a rate expression should resolve to
   Ir.TimeFunc "seasonal", not emit E100. ─────────────────────────────────── *)

let test_bare_func_name_in_rate () =
  let src = {|
    compartments { S, I, R }
    parameters {
      gamma : rate
      N0    : count
      I0    : count
    }
    forcing {
      seasonal : sinusoidal 'ratio {
        amplitude = 0.3
        period    = 365.0
        phase     = 0.0
        baseline  = 1.0
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ seasonal * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init {
      S = N0 - I0
      I = I0
    }
    simulate { from = 0 'days  to = 365 'days }
  |} in
  match Compiler.compile ~name:"test_bare_func" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let infection = find_transition m "infection" in
    if not (expr_contains_time_func "seasonal" infection.Ir.rate) then
      Alcotest.fail "bare 'seasonal' in rate should resolve to Ir.TimeFunc \"seasonal\""

(* ── Unknown EFuncCall emits E100, not silent 0.0 ────────────────────────────
   A misspelled function call like `seassonal()` should produce an E100 error. *)

let test_unknown_func_call_e100 () =
  let src = {|
    compartments { S, I, R }
    parameters {
      gamma : rate
      N0    : count
      I0    : count
    }
    forcing {
      seasonal : sinusoidal 'ratio {
        amplitude = 0.3
        period    = 365.0
        phase     = 0.0
        baseline  = 1.0
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ seassonal() * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init {
      S = N0 - I0
      I = I0
    }
    simulate { from = 0 'days  to = 365 'days }
  |} in
  let lexbuf = Lexing.from_string src in
  let decls =
    try Parser.file Lexer.token lexbuf
    with _ -> Alcotest.fail "parse failed"
  in
  let (_model, ctx, _summary) = Expander.expand_detail "test_unk_func" decls in
  let errors = ctx.diags.Diagnostics.diags
    |> List.filter (fun d -> d.Diagnostics.severity = Diagnostics.Error)
  in
  let found_e100 = List.exists (fun d -> d.Diagnostics.code = "E100") errors in
  Alcotest.(check bool) "E100 for unknown function call" true found_e100

(* ── Time function param args preserved ─────────────────────────────────────
   Compile a model with a sinusoidal function where amplitude is a parameter.
   The compiled Sinusoidal.amplitude should be Ir.Param "alpha", not Ir.Const 0.0.*)

let test_time_func_param_arg () =
  let src = {|
    compartments { S, I, R }
    parameters {
      alpha : positive
      gamma : rate
      N0    : count
      I0    : count
    }
    forcing {
      seasonal : sinusoidal 'ratio {
        amplitude = alpha
        period    = 365.0
        phase     = 0.0
        baseline  = 1.0
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ seasonal(t) * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init {
      S = N0 - I0
      I = I0
    }
    simulate { from = 0 'days  to = 365 'days }
  |} in
  match Compiler.compile ~name:"test_tf_param" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let tf = List.find (fun (t : Ir.time_function) -> t.Ir.name = "seasonal") m.Ir.time_functions in
    (match tf.Ir.kind with
     | Ir.Sinusoidal s ->
       (match s.Ir.amplitude with
        | Ir.Param "alpha" -> ()
        | Ir.Const 0.0     -> Alcotest.fail "amplitude was silently converted to 0.0 (param not preserved)"
        | other ->
          Alcotest.failf "expected Ir.Param \"alpha\", got: %s"
            (Serde.model_to_string { m with Ir.time_functions =
               [{ tf with Ir.kind = Ir.Sinusoidal { s with Ir.amplitude = other } }] }))
     | _ -> Alcotest.fail "expected Sinusoidal kind")

(* ── Layer 3: age-targeted SIA ────────────────────────────────────────────── *)

let test_polio_age_sia_targets_under5 () =
  let src = read_file (Filename.concat golden_dir "polio_age.camdl") in
  match Compiler.compile ~name:"polio_age" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (* There should be exactly one intervention named sia_round_1 *)
    let iv = match List.find_opt (fun (iv : Ir.intervention) -> iv.name = "sia_round_1") m.interventions with
      | Some iv -> iv
      | None -> Alcotest.fail "sia_round_1 intervention not found"
    in
    (* Its only action should transfer S_under5 → V_under5 (not S_over5) *)
    (match iv.actions with
     | [ Ir.FractionTransfer { src; dst; _ } ] ->
       Alcotest.(check string) "src is S_under5" "S_under5" src;
       Alcotest.(check (option string)) "dst is V_under5" (Some "V_under5") dst
     | _ -> Alcotest.fail "expected exactly one FractionTransfer action")

(* ── Layer 4: where p!=q guard filters diagonal importation ─────────────── *)

let test_spatial_5_importation_count () =
  let src = read_file (Filename.concat golden_dir "polio_spatial_5.camdl") in
  match Compiler.compile ~name:"polio_spatial_5" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (* 5 patches × 5 compartments (S, E, I, R, V) = 25 compartments *)
    Alcotest.(check int) "25 compartments" 25 (List.length m.compartments);
    (* importation[p,q where p!=q]: 5×5 - 5 = 20 transitions *)
    let imports = List.filter (fun (t : Ir.transition) ->
      let n = t.name in
      String.length n > 12 &&
      String.sub n 0 12 = "importation_"
    ) m.transitions in
    Alcotest.(check int) "20 importation transitions (where p!=q)" 20 (List.length imports);
    (* No self-loop: importation_north_north must not exist *)
    let has_self = List.exists (fun (t : Ir.transition) ->
      t.name = "importation_north_north" ||
      t.name = "importation_south_south" ||
      t.name = "importation_center_center"
    ) m.transitions in
    Alcotest.(check bool) "no self-loop importation" false has_self

(* ── preset_enable roundtrip ─────────────────────────────────────────────────
   Compile seir_vaccine.camdl and verify the with_sia preset has
   preset_enable = ["sia_round_1"]. ─────────────────────────────────────── *)

let test_preset_enable_seir_vaccine () =
  let src = read_file (Filename.concat golden_dir "seir_vaccine.camdl") in
  match Compiler.compile ~name:"seir_vaccine" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let with_sia = match List.find_opt (fun (p : Ir.preset) -> p.Ir.preset_name = "with_sia") m.Ir.presets with
      | Some p -> p
      | None   -> Alcotest.fail "with_sia preset not found"
    in
    Alcotest.(check (list string)) "with_sia preset_enable"
      ["sia_round_1"] with_sia.Ir.preset_enable

(* ── origin + date() ──────────────────────────────────────────────────────── *)

let test_date_to_const () =
  (* 2019-07-01 − 2019-01-01 = 181 days *)
  let src = {|
    time_unit = 'days
    origin = date("2019-01-01")
    compartments { S }
    simulate { from = date("2019-01-01")  to = date("2019-07-01") }
  |} in
  match Compiler.compile ~name:"t" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    Alcotest.(check (option string)) "origin stored" (Some "2019-01-01") m.Ir.origin;
    Alcotest.(check (float 1e-9)) "t_start = 0" 0.0 m.Ir.simulation.Ir.t_start;
    Alcotest.(check (float 1e-9)) "t_end = 181 days" 181.0 m.Ir.simulation.Ir.t_end

let test_date_requires_origin () =
  let src = {|
    time_unit = 'days
    compartments { S }
    simulate { from = date("2019-07-01")  to = date("2019-07-01") }
  |} in
  let lexbuf = Lexing.from_string src in
  let decls = try Parser.file Lexer.token lexbuf
              with _ -> Alcotest.fail "parse failed" in
  let (_model, ctx, _summary) = Expander.expand_detail "t" decls in
  let errors = ctx.diags.Diagnostics.diags
    |> List.filter (fun d -> d.Diagnostics.severity = Diagnostics.Error) in
  let found_e220 = List.exists (fun d -> d.Diagnostics.code = "E220") errors in
  Alcotest.(check bool) "E220 emitted when origin missing" true found_e220

(* A negative lower bound (e.g. a seed time before the origin, `tau : instant
   in [-40, 120]`) must survive, not be silently floored to 0: a negated
   literal in a bound must const-evaluate rather than hit the 0.0 fallback. *)
let test_negative_lower_bound () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta : rate
      gamma : rate
      tau  : real in [-40.0, 120.0]
    }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * (I / N) + tau * 0.0
      recovery  : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 60 'days }
  |} in
  match Compiler.compile ~name:"t" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    let tau = List.find (fun (p : Ir.parameter) -> p.name = "tau") m.Ir.parameters in
    (match (Ir.param_bounds tau) with
     | Some (lo, hi) ->
       Alcotest.(check (float 1e-9)) "lower bound preserved (not floored to 0)" (-40.0) lo;
       Alcotest.(check (float 1e-9)) "upper bound preserved" 120.0 hi
     | None -> Alcotest.fail "tau should carry bounds")

(* ── Prior distribution syntax ──────────────────────────────────────────
   Test that ~ prior(...) syntax parses and produces correct IR priors. *)


let find_param (m : Ir.model) name =
  List.find (fun (p : Ir.parameter) -> p.name = name) m.parameters

let test_prior_log_normal () =
  let src = {|
    time_unit = 'days
    parameters {
      beta : rate in [0.01, 2.0] ~ log_normal(mu = -1.0, sigma = 0.5)
      N0   : count in [100, 1000000]
    }
    compartments { S, I, R }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
    }
    init { S = N0 - 10  I = 10  R = 0 }
    simulate { from = 0 'days  to = 100 'days }
  |} in
  let m = compile_expect_ok src in
  let beta = find_param m "beta" in
  match (Ir.param_prior_dist beta) with
  | Some (Ir.LogNormal { mu; sigma }) ->
    Alcotest.(check (float 1e-10)) "mu" (-1.0) mu;
    Alcotest.(check (float 1e-10)) "sigma" 0.5 sigma
  | _ -> Alcotest.fail "expected LogNormal prior"

let test_prior_beta () =
  let src = {|
    time_unit = 'days
    parameters {
      rho  : probability in [0.01, 1.0] ~ beta(alpha = 2.0, beta = 5.0)
      N0   : count in [100, 1000000]
    }
    compartments { S }
    init { S = N0 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let rho = find_param m "rho" in
  match (Ir.param_prior_dist rho) with
  | Some (Ir.Beta { alpha; beta }) ->
    Alcotest.(check (float 1e-10)) "alpha" 2.0 alpha;
    Alcotest.(check (float 1e-10)) "beta" 5.0 beta
  | _ -> Alcotest.fail "expected Beta prior"

let test_prior_gamma_with_rate_kwarg () =
  (* 'rate' is a DSL keyword — make sure it works as a prior kwarg name *)
  let src = {|
    time_unit = 'days
    parameters {
      x : positive in [0.01, 100.0] ~ gamma(shape = 2.0, rate = 0.1)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let x = find_param m "x" in
  match (Ir.param_prior_dist x) with
  | Some (Ir.Gamma { shape; rate }) ->
    Alcotest.(check (float 1e-10)) "shape" 2.0 shape;
    Alcotest.(check (float 1e-10)) "rate" 0.1 rate
  | _ -> Alcotest.fail "expected Gamma prior"

let test_prior_half_normal () =
  let src = {|
    time_unit = 'days
    parameters {
      sigma_noise : positive in [0.001, 10.0] ~ half_normal(sigma = 0.5)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let p = find_param m "sigma_noise" in
  match (Ir.param_prior_dist p) with
  | Some (Ir.HalfNormal { sigma }) ->
    Alcotest.(check (float 1e-10)) "sigma" 0.5 sigma
  | _ -> Alcotest.fail "expected HalfNormal prior"

let test_prior_log_uniform () =
  let src = {|
    time_unit = 'days
    parameters {
      kappa : rate in [1e-5, 1e-2] ~ log_uniform(lower = 1e-5, upper = 1e-2)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let p = find_param m "kappa" in
  match (Ir.param_prior_dist p) with
  | Some (Ir.LogUniform { lu_lower; lu_upper }) ->
    Alcotest.(check (float 1e-12)) "lower" 1e-5 lu_lower;
    Alcotest.(check (float 1e-12)) "upper" 1e-2 lu_upper
  | _ -> Alcotest.fail "expected LogUniform prior"

let test_prior_log_uniform_nonpositive_errors () =
  (* log_uniform is uniform on the log scale → bounds must be > 0. *)
  compile_expect_error_code ~code:"E235" ~contains:"lower > 0" {|
    time_unit = 'days
    parameters {
      x : rate in [0.0, 1.0] ~ log_uniform(lower = 0.0, upper = 1.0)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |}

let test_prior_truncated_normal_bounds_from_decl () =
  (* truncated_normal reads its truncation bounds from the param's `in [..]`. *)
  let src = {|
    time_unit = 'days
    parameters {
      take : probability in [0.3, 1.0] ~ truncated_normal(mean = 0.7, sd = 0.2)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let p = find_param m "take" in
  match (Ir.param_prior_dist p) with
  | Some (Ir.TruncatedNormal { tn_mean; tn_sd; tn_lower; tn_upper }) ->
    Alcotest.(check (float 1e-12)) "mean"  0.7 tn_mean;
    Alcotest.(check (float 1e-12)) "sd"    0.2 tn_sd;
    Alcotest.(check (float 1e-12)) "lower" 0.3 tn_lower;
    Alcotest.(check (float 1e-12)) "upper" 1.0 tn_upper
  | _ -> Alcotest.fail "expected TruncatedNormal prior"

let test_prior_truncated_normal_requires_bounds () =
  (* No `in [..]` → truncated_normal has nothing to truncate to → E285. *)
  compile_expect_error_code ~code:"E285" ~contains:"requires explicit bounds" {|
    time_unit = 'days
    parameters {
      take : probability ~ truncated_normal(mean = 0.7, sd = 0.2)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |}

let test_prior_log_uniform_not_poolable () =
  (* A param-reference arg makes a prior hierarchical; log_uniform can't be,
     so it must report E286 (a diagnostic), not ICE in hierarchical_kind_of_name. *)
  compile_expect_error_code ~code:"E286" ~contains:"cannot be hierarchical" {|
    time_unit = 'days
    parameters {
      hi    : positive in [1e-3, 1.0] ~ half_normal(sigma = 0.1)
      kappa : rate in [1e-5, 1e-2] ~ log_uniform(lower = 1e-5, upper = hi)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |}

let test_no_prior_is_none () =
  let src = {|
    time_unit = 'days
    parameters {
      N0 : count in [100, 1000000]
    }
    compartments { S }
    init { S = N0 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let n0 = find_param m "N0" in
  Alcotest.(check bool) "no prior means None" true ((Ir.param_prior_dist n0) = None)

let test_indexed_param_shares_prior () =
  (* Indexed parameters: the prior applies to all expanded instances *)
  let src = {|
    time_unit = 'days
    dimensions {
      patch = [north, south, east]
    }
    parameters {
      R0[patch] : positive in [1.0, 10.0] ~ log_normal(mu = 1.0, sigma = 0.3)
      N0        : count in [100, 1000000]
    }
    compartments { S }
    init { S = N0 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let expected = Ir.LogNormal { mu = 1.0; sigma = 0.3 } in
  List.iter (fun name ->
    let p = find_param m name in
    match (Ir.param_prior_dist p) with
    | Some pd when pd = expected -> ()
    | _ -> Alcotest.failf "%s should have LogNormal prior" name
  ) ["R0_north"; "R0_south"; "R0_east"]

let test_unknown_prior_errors () =
  let src = {|
    time_unit = 'days
    parameters {
      x : rate in [0.01, 1.0] ~ weibull(shape = 2.0, scale = 1.0)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  compile_expect_error_code ~code:"E232" ~contains:"parameter 'x'" src

(* Wrapper — the prior-arg tests all need a minimal compile-clean model. *)
let src_with_prior prior_expr = Printf.sprintf {|
    time_unit = 'days
    parameters {
      beta : rate in [0.01, 2.0] ~ %s
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} prior_expr

(* ── E230: non-constant prior argument ──────────────────────────────────── *)

let test_e230_non_const_arg () =
  (* A reference to a declared parameter in a prior arg is legitimately
     non-const (it is a hyperparent, making the prior hierarchical). An
     undeclared name is an error, caught by the generic name-resolution
     pass as E100 "undeclared name". *)
  let src = {|
    time_unit = 'days
    parameters {
      beta : rate in [0.01, 2.0] ~ log_normal(mu = undeclared, sigma = 0.5)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  compile_expect_error_code ~code:"E100" ~contains:"undeclared" src

(* ── E231: missing required kwarg ──────────────────────────────────────── *)

let test_e231_missing_kwarg () =
  compile_expect_error_code ~code:"E231" ~contains:"parameter 'beta'"
    (src_with_prior "log_normal(mu = -1.0)")

let test_e231_missing_kwarg_half_normal () =
  compile_expect_error_code ~code:"E231" ~contains:"sigma"
    (src_with_prior "half_normal()")

(* ── E233: unknown / extra kwarg ───────────────────────────────────────── *)

let test_e233_unknown_kwarg () =
  compile_expect_error_code ~code:"E233" ~contains:"extra"
    (src_with_prior "log_normal(mu = -1.0, sigma = 0.5, extra = 99)")

let test_e233_typo_kwarg () =
  (* 'mean' instead of 'mu' — common mistake, good test of the error's
     discoverability. *)
  compile_expect_error_code ~code:"E233" ~contains:"log_normal"
    (src_with_prior "log_normal(mean = -1.0, sigma = 0.5)")

(* ── E234: duplicate kwarg ─────────────────────────────────────────────── *)

let test_e234_duplicate_kwarg () =
  compile_expect_error_code ~code:"E234" ~contains:"duplicate"
    (src_with_prior "log_normal(mu = -1.0, mu = -5.0, sigma = 0.5)")

(* ── E235: invalid distribution values ─────────────────────────────────── *)

let test_e235_uniform_inverted () =
  compile_expect_error_code ~code:"E235" ~contains:"lower < upper"
    (src_with_prior "uniform(lower = 5.0, upper = 1.0)")

let test_e235_beta_negative_alpha () =
  compile_expect_error_code ~code:"E235" ~contains:"alpha"
    (src_with_prior "beta(alpha = -1.0, beta = 2.0)")

let test_e235_gamma_zero_shape () =
  compile_expect_error_code ~code:"E235" ~contains:"shape"
    (src_with_prior "gamma(shape = 0.0, rate = 1.0)")

let test_e235_exponential_zero_rate () =
  compile_expect_error_code ~code:"E235" ~contains:"rate"
    (src_with_prior "exponential(rate = 0.0)")

let test_e235_normal_negative_sigma () =
  compile_expect_error_code ~code:"E235" ~contains:"sigma"
    (src_with_prior "normal(mu = 0.0, sigma = -1.0)")

let test_e235_half_normal_zero_sigma () =
  compile_expect_error_code ~code:"E235" ~contains:"sigma"
    (src_with_prior "half_normal(sigma = 0.0)")

(* ── Additional distributions: parse + value round-trip ────────────────── *)

let test_prior_uniform () =
  let src = {|
    time_unit = 'days
    parameters {
      beta : rate in [0.0, 10.0] ~ uniform(lower = 0.1, upper = 2.0)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  match (Ir.param_prior_dist (find_param m "beta")) with
  | Some (Ir.Uniform { lower; upper }) ->
    Alcotest.(check (float 1e-10)) "lower" 0.1 lower;
    Alcotest.(check (float 1e-10)) "upper" 2.0 upper
  | _ -> Alcotest.fail "expected Uniform prior"

let test_prior_normal () =
  let src = {|
    time_unit = 'days
    parameters {
      beta : rate in [0.0, 10.0] ~ normal(mu = 0.3, sigma = 0.1)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  match (Ir.param_prior_dist (find_param m "beta")) with
  | Some (Ir.Normal_p { mean; sd }) ->
    Alcotest.(check (float 1e-10)) "mean" 0.3 mean;
    Alcotest.(check (float 1e-10)) "sd" 0.1 sd
  | _ -> Alcotest.fail "expected Normal prior"

let test_prior_exponential () =
  let src = {|
    time_unit = 'days
    parameters {
      lambda : rate in [0.0, 100.0] ~ exponential(rate = 2.5)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  match (Ir.param_prior_dist (find_param m "lambda")) with
  | Some (Ir.Exponential { rate }) ->
    Alcotest.(check (float 1e-10)) "rate" 2.5 rate
  | _ -> Alcotest.fail "expected Exponential prior"

(* ── Compile-time arithmetic in prior arguments ────────────────────────── *)

let test_prior_arg_arithmetic () =
  (* Users often encode priors via arithmetic of literals — e.g. when a
     review paper reports a 95% CI that translates to mu ± 1.96*sigma,
     or when combining multiple constants. The const-evaluator should
     handle +, -, *, /, ^ on literals transparently. *)
  let src = {|
    time_unit = 'days
    parameters {
      beta : rate in [0.01, 10.0] ~ log_normal(mu = -1.0 * 2.0 + 0.5, sigma = 1.0 / 4.0)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  match (Ir.param_prior_dist (find_param m "beta")) with
  | Some (Ir.LogNormal { mu; sigma }) ->
    Alcotest.(check (float 1e-12)) "mu = -1.5" (-1.5) mu;
    Alcotest.(check (float 1e-12)) "sigma = 0.25" 0.25 sigma
  | _ -> Alcotest.fail "expected LogNormal prior"

let test_prior_arg_log_function () =
  (* `mu = log(0.3)` is the canonical way to encode a log_normal with
     a named median; the const-evaluator must fold the `EFuncCall`. *)
  let src = {|
    time_unit = 'days
    parameters {
      beta : rate in [0.01, 10.0] ~ log_normal(mu = log(0.3), sigma = 0.5)
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  match (Ir.param_prior_dist (find_param m "beta")) with
  | Some (Ir.LogNormal { mu; sigma }) ->
    Alcotest.(check (float 1e-12)) "mu = log(0.3)" (log 0.3) mu;
    Alcotest.(check (float 1e-12)) "sigma" 0.5 sigma
  | _ -> Alcotest.fail "expected LogNormal prior"

(* A unit literal in a prior argument is converted to model units, also
   inside a function: under weeks, `log(0.2 'per_day)` is ln 1.4 (a median of
   1.4 per week) and `0.2 'per_day` is 1.4 (proposal 2026-11-06 §5.9). *)
let test_prior_unit_literal_converted () =
  let src prior = Printf.sprintf {|
    time_unit = 'weeks
    parameters {
      beta : rate ~ %s
    }
    compartments { S, I }
    transitions { recovery : I --> S @ beta * I }
    init { S = 1  I = 1 }
    simulate { from = 0 'weeks  to = 1 'weeks }
  |} prior in
  (match Ir.param_prior_dist (find_param (compile_expect_ok
           (src "log_normal(mu = log(0.2 'per_day), sigma = 0.5)")) "beta") with
   | Some (Ir.LogNormal { mu; sigma }) ->
     Alcotest.(check (float 1e-12)) "mu = ln 1.4" (log 1.4) mu;
     Alcotest.(check (float 1e-12)) "sigma unchanged" 0.5 sigma
   | _ -> Alcotest.fail "expected LogNormal prior");
  match Ir.param_prior_dist (find_param (compile_expect_ok
          (src "normal(mu = 0.2 'per_day, sigma = 0.1 'per_day)")) "beta") with
  | Some (Ir.Normal_p { mean; sd }) ->
    Alcotest.(check (float 1e-12)) "mean = 1.4 per week" 1.4 mean;
    Alcotest.(check (float 1e-12)) "sd = 0.7 per week" 0.7 sd
  | _ -> Alcotest.fail "expected Normal prior"

(* Unit invariance of priors (proposal 2026-11-06 §7.4). A prior written with
   unit literals in conventional positions is one belief about the physical
   quantity, whatever the time unit: compiled under days and under weeks, its
   log-density at the same physical value differs by exactly the log Jacobian
   of the change of coordinates, -ln 7 for a rate (θ_w = 7 θ_d) and +ln 7 for a
   duration (θ_w = θ_d / 7). Densities here are closed forms written for the
   test; the Gamma's log Γ(shape) cancels, the shape being unit-free. *)
let test_prior_unit_invariance () =
  let logpdf (d : Ir.prior_dist) x =
    let pi = 4.0 *. atan 1.0 in
    match d with
    | Ir.Normal_p { mean; sd } ->
      -. log sd -. 0.5 *. log (2.0 *. pi) -. 0.5 *. ((x -. mean) /. sd) ** 2.0
    | Ir.LogNormal { mu; sigma } ->
      -. log x -. log sigma -. 0.5 *. log (2.0 *. pi) -. 0.5 *. ((log x -. mu) /. sigma) ** 2.0
    | Ir.Uniform { lower; upper } -> -. log (upper -. lower)
    | Ir.HalfNormal { sigma } ->
      log 2.0 -. log sigma -. 0.5 *. log (2.0 *. pi) -. 0.5 *. (x /. sigma) ** 2.0
    | Ir.Gamma { shape; rate } -> shape *. log rate +. (shape -. 1.0) *. log x -. rate *. x
    | Ir.Exponential { rate } -> log rate -. rate *. x
    | Ir.LogUniform { lu_lower; lu_upper } -> -. log x -. log (log lu_upper -. log lu_lower)
    | _ -> Alcotest.fail "family not covered by this test"
  in
  let compile unit_ prior kind =
    let src = Printf.sprintf {|
      time_unit = '%s
      parameters { theta : %s ~ %s }
      compartments { S, I }
      transitions { recovery : I --> S @ %s }
      init { S = 1  I = 1 }
      simulate { from = 0 'days  to = 7 'days }
    |} unit_ kind prior (if kind = "rate" then "theta * I" else "I / theta") in
    match Ir.param_prior_dist (find_param (compile_expect_ok src) "theta") with
    | Some d -> d
    | None -> Alcotest.fail "expected a prior"
  in
  let check ?(kind = "rate") prior theta_days =
    let d = compile "days" prior kind and w = compile "weeks" prior kind in
    let theta_weeks, jacobian =
      if kind = "rate" then (7.0 *. theta_days, -. log 7.0)
      else (theta_days /. 7.0, log 7.0) in
    Alcotest.(check (float 1e-9)) prior jacobian
      (logpdf w theta_weeks -. logpdf d theta_days)
  in
  check "normal(mu = 0.2 'per_day, sigma = 0.05 'per_day)" 0.23;
  check "uniform(lower = 0.1 'per_day, upper = 0.5 'per_day)" 0.3;
  check "log_normal(mu = log(0.2 'per_day), sigma = 0.5)" 0.17;
  check "half_normal(sigma = 0.1 'per_day)" 0.08;
  check "gamma(shape = 2, rate = 10 'days)" 0.15;
  check "exponential(rate = 5 'days)" 0.3;
  check "log_uniform(lower = 0.01 'per_day, upper = 1 'per_day)" 0.2;
  check ~kind:"duration" "normal(mu = 5 'days, sigma = 1 'days)" 4.2

(* An attack rate over a literal population size (proposal 2026-11-06 §5.2).
   Declared as a typed constant, or as a one-off 'count, it compiles and its
   reported dimension is a pure number, (0, 0) on the quantity node; the
   compiler is checked to infer that, not only to accept the model. Written
   with bare numbers, `(1000 - S) / 1000` is E302, and the diagnostic names
   both fixes and says why, without calling the arithmetic invalid. *)
let test_attack_rate_literal_population () =
  with_dim_check_enabled @@ fun () ->
  let src ?(lets = "") body = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate }
    let N = S + I + R
    %s
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    quantities { attack_rate = final(%s) }
    simulate { from = 0 'days  to = 10 'days }
  |} lets body in
  let dim_of m =
    match List.find_opt (fun (q : Ir.quantity) -> q.q_name = "attack_rate") m.Ir.quantities with
    | Some q -> q.q_dimension
    | None -> Alcotest.fail "no attack_rate quantity" in
  Alcotest.(check (option (pair int int))) "typed constant: dimensionless"
    (Some (0, 0))
    (dim_of (compile_expect_ok (src ~lets:"let N0 : count = 1000" "(N0 - S) / N0")));
  Alcotest.(check (option (pair int int))) "'count literal: dimensionless"
    (Some (0, 0)) (dim_of (compile_expect_ok (src "1 - S / (1000 'count)")));
  (* a derived quantity's literal is a pure number, so a power of pure numbers
     is dimensionless rather than undetermined *)
  let derived = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    quantities {
      peak = final(I)
      pw   = 2 ^ (peak / peak)
    }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  (match List.find_opt (fun (q : Ir.quantity) -> q.q_name = "pw")
           (compile_expect_ok derived).Ir.quantities with
   | Some q -> Alcotest.(check (option (pair int int))) "derived power: dimensionless"
                 (Some (0, 0)) q.q_dimension
   | None -> Alcotest.fail "no pw quantity");
  let diags = Compiler.collect_diagnostics ~name:"attack" (src "(1000 - S) / 1000") in
  match List.find_opt (fun (d : Diagnostics.diagnostic) -> d.code = "E302") diags with
  | None -> Alcotest.fail "expected E302 for bare-number population"
  | Some d ->
    let has s = contains_substring ~needle:s
        (d.message ^ " " ^ Option.value ~default:"" d.detail ^ " " ^ Option.value ~default:"" d.hint) in
    Alcotest.(check bool) "names the typed-constant fix" true (has "let <name> : count = 1000");
    Alcotest.(check bool) "names the unit-literal fix" true (has "1000 'count");
    Alcotest.(check bool) "explains why" true (has "gets a dimension only from where it stands");
    Alcotest.(check bool) "does not call it invalid" false (has "invalid" || has "meaningless")

let test_prior_arg_exp_and_sqrt () =
  (* Exercise exp() and sqrt() in const position — less common than log
     but same path through is_const_expr/eval_const_expr. *)
  let src = {|
    time_unit = 'days
    parameters {
      beta : rate in [0.01, 10.0] ~ gamma(shape = sqrt(9.0), rate = exp(0.0))
    }
    compartments { S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  match (Ir.param_prior_dist (find_param m "beta")) with
  | Some (Ir.Gamma { shape; rate }) ->
    Alcotest.(check (float 1e-12)) "shape = sqrt(9)" 3.0 shape;
    Alcotest.(check (float 1e-12)) "rate = exp(0)" 1.0 rate
  | _ -> Alcotest.fail "expected Gamma prior"

(* ── Observation projections on stratified compartments ────────────────────
   `sum(E)` on a hand-staged `E` (E_e1, E_e2, E_e3) expands to
   `CurrentPopSum [E_e1; E_e2; E_e3]`, the total across all strata, as the
   bare name does in a rate expression (`resolve_ident_name`, language spec
   §5.1). A bare `E` here is E280: hand-rolled staging declared in
   `dimensions {}` is a population stratum (the observation-boundary tests
   below). *)
let test_prevalence_on_stratified_compartment () =
  let src = {|
    time_unit = 'days
    compartments { S, E, I, R }
    dimensions { latent_stage = [e1, e2, e3] }
    stratify(by = latent_stage, only = [E])
    parameters {
      beta  : rate in [0.001, 2.0]
      sigma : rate in [0.01, 1.0]
      gamma : rate in [0.01, 1.0]
      k     : real in [1.0, 100.0]
    }
    transitions {
      infection : S --> E[e1] @ beta * S * I / (S + E + I + R)
      latent[(s, s_next) in consecutive(latent_stage)]
        : E[s] --> E[s_next] @ 3 * sigma * E[s]
      onset : E[e3] --> I @ 3 * sigma * E[e3]
      recovery : I --> R @ gamma * I
    }
    observations {
      in_latent {
        columns       { time : time, in_latent : count }
        projected  = sum(E)
        emit_schedule = every 1 'days
        in_latent ~ neg_binomial(mean = projected, r = k)
      }
    }
    init { S = 990  E[e1] = 5  I = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m = compile_expect_ok src in
  match m.observations with
  | [obs] ->
    (match obs.projection with
     | Ir.CurrentPopSum names ->
       Alcotest.(check (list string))
         "prevalence(E) expands to all Erlang substages"
         ["E_e1"; "E_e2"; "E_e3"] names
     | Ir.CurrentPop name ->
       Alcotest.failf
         "expected CurrentPopSum over Erlang substages; got CurrentPop(%s)" name
     | _ ->
       Alcotest.fail "expected CurrentPopSum projection")
  | _ -> Alcotest.fail "expected exactly one observation block"

(* Fully-indexed prevalence on a stratified compartment picks a specific
   stratum (not a sum). Guards against over-eagerly sum-expanding when
   the user wanted one. *)
let test_prevalence_fully_indexed_stratified () =
  let src = {|
    time_unit = 'days
    compartments { S, E, I, R }
    dimensions { latent_stage = [e1, e2, e3] }
    stratify(by = latent_stage, only = [E])
    parameters {
      beta  : rate in [0.001, 2.0]
      sigma : rate in [0.01, 1.0]
      gamma : rate in [0.01, 1.0]
      k     : real in [1.0, 100.0]
    }
    transitions {
      infection : S --> E[e1] @ beta * S * I / (S + E + I + R)
      latent[(s, s_next) in consecutive(latent_stage)]
        : E[s] --> E[s_next] @ 3 * sigma * E[s]
      onset : E[e3] --> I @ 3 * sigma * E[e3]
      recovery : I --> R @ gamma * I
    }
    observations {
      first_latent {
        columns       { time : time, first_latent : count }
        projected  = E[e1]
        emit_schedule = every 1 'days
        first_latent ~ neg_binomial(mean = projected, r = k)
      }
    }
    init { S = 990  E[e1] = 5  I = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).projection with
  | Ir.CurrentPop "E_e1" -> ()
  | Ir.CurrentPopSum _ ->
    Alcotest.fail "fully-indexed prevalence must not sum over strata"
  | Ir.CurrentPop other ->
    Alcotest.failf "expected CurrentPop E_e1, got CurrentPop %s" other
  | _ -> Alcotest.fail "expected CurrentPop projection"

(* Unstratified compartment: the bare name is the one compartment's count. *)
let test_prevalence_unstratified () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta  : rate in [0.001, 2.0]
      gamma : rate in [0.01, 1.0]
      k     : real in [1.0, 100.0]
    }
    transitions {
      infection : S --> I @ beta * S * I
      recovery  : I --> R @ gamma * I
    }
    observations {
      prev {
        columns       { time : time, prev : count }
        projected  = I
        emit_schedule = every 1 'days
        prev ~ neg_binomial(mean = projected, r = k)
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).projection with
  | Ir.CurrentPop "I" -> ()
  | _ -> Alcotest.fail "expected CurrentPop I on unstratified compartment"

(* ── Observation incidence on stratified transitions ───────────────────────
   Symmetric to the prevalence-on-stratified tests above. On a stratified
   `infection[a in age]` family, a bare `incidence(infection)` is E280 (the
   aggregation must be stated), and the stated sum
   `sum(a in age, incidence(infection[a]))` expands to the per-stratum
   cumulative flows (`CumulativeFlowSum [infection_child; infection_adult]`),
   per language spec §25.4. gh#160/#164/#165 (Defect A): the family name was
   emitted as a bare `CumulativeFlow "infection"`, a name not present after
   expansion, and failed with E507. *)

let stratified_age_seir_with_obs obs_block =
  Printf.sprintf {|
    time_unit = 'days
    compartments { S, E, I, R }
    dimensions { age = [child, adult] }
    stratify(by = age)
    let N_local[a in age] = S[a] + E[a] + I[a] + R[a]
    parameters {
      beta  : rate in [0.001, 0.5]
      sigma : rate in [0.01, 1.0]
      gamma : rate in [0.01, 1.0]
      k     : real in [0.1, 100.0]
    }
    tables { C_age[a: age, b: age] : positive = [[12.0, 4.0], [4.0, 8.0]] }
    transitions {
      infection[a in age] : S[a] --> E[a]
        @ beta * S[a] * sum(b in age, C_age[a, b] * I[b] / N_local[b])
      progression[a in age] : E[a] --> I[a]  @ sigma * E[a]
      recovery[a in age]    : I[a] --> R[a]  @ gamma * I[a]
    }
    %s
    init { S[child] = 4990  S[adult] = 5000  I[child] = 10 }
    simulate { from = 0 'days  to = 50 'days }
  |} obs_block

(* Cross-strata aggregation gate: a bare un-indexed `incidence(infection)` on a
   stratified model is an error (E280). It would silently sum all strata and
   apply reporting uniformly; the modeller must state the aggregation
   explicitly. *)
let test_incidence_unindexed_cross_strata_is_rejected () =
  let src = stratified_age_seir_with_obs {|
    observations {
      weekly_cases {
        columns       { time : time, weekly_cases : count }
        covers        = closing_at(time, 7 'days)
        projected  = incidence(infection)
        emit_schedule = every 7 'days
        weekly_cases ~ neg_binomial(mean = projected, r = k)
      }
    }
  |} in
  compile_expect_error_code ~code:"E280" ~contains:"sum" src

(* gh#677. The same bare family on an indexed stream compiled clean and scored
   every row against the pooled total: `weekly_cases_child` and
   `weekly_cases_adult` both lowered to
   `CumulativeFlowSum [infection_child; infection_adult]`. E280 was skipped
   because it was conditioned on the stream being un-indexed. The fix the hint
   names is the stream's own binder. *)
let test_gh677_indexed_stream_bare_family_is_rejected () =
  let src = stratified_age_seir_with_obs {|
    observations {
      weekly_cases[a in age] {
        columns       { time : time, age : dim, weekly_cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection)
        weekly_cases ~ neg_binomial(mean = projected, r = k)
      }
    }
  |} in
  compile_expect_error_code ~code:"E280"
    ~contains:"projected = incidence(infection[a])" src

(* A family stratified over more dimensions than the stream is indexed by: the
   per-row form indexes the shared axis by the stream's binder and sums the
   rest. The hint's form must compile — checked below. *)
let gh677_two_dim_src projected = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult]  patch = [north, south] }
    stratify(by = age)
    stratify(by = patch)
    parameters { beta : rate  rho : probability }
    transitions {
      infection[a in age, p in patch] : S[a,p] --> I[a,p] @ beta * S[a,p]
    }
    observations {
      cases[p in patch] {
        columns   { time : time, patch : dim, cases : count }
        covers    = closing_at(time, 1 'days)
        projected = %s
        cases ~ poisson(rate = rho * projected)
      }
    }
    init { S[a in age, p in patch] = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |} projected

let test_gh677_partially_indexed_stream_hint_sums_the_rest () =
  compile_expect_error_code ~code:"E280"
    ~contains:"projected = sum(a in age, incidence(infection[a, p]))"
    (gh677_two_dim_src "incidence(infection)")

let test_gh677_hinted_forms_compile () =
  (* Per-row form: each patch row reads its own patch, summed over age. *)
  (match Compiler.compile ~name:"gh677_row"
           (gh677_two_dim_src "sum(a in age, incidence(infection[a, p]))") with
   | Error e -> Alcotest.failf "the per-row form E280 prints must compile: %s" e
   | Ok m ->
     let proj name =
       (List.find (fun (o : Ir.observation_model) -> o.Ir.name = name)
          m.Ir.observations).Ir.projection in
     (match proj "cases_north", proj "cases_south" with
      | Ir.CumulativeFlowSum n, Ir.CumulativeFlowSum s ->
        Alcotest.(check (list string)) "north row reads north only"
          ["infection_child_north"; "infection_adult_north"] n;
        Alcotest.(check (list string)) "south row reads south only"
          ["infection_child_south"; "infection_adult_south"] s
      | _ -> Alcotest.fail "expected a CumulativeFlowSum per row"));
  (* Pooled form: the explicit spelling of the total over every cell. *)
  match Compiler.compile ~name:"gh677_pooled"
          (gh677_two_dim_src
             "sum(a in age, sum(q in patch, incidence(infection[a, q])))") with
  | Error e -> Alcotest.failf "the pooled form E280 prints must compile: %s" e
  | Ok _ -> ()

(* ── gh#478: prevalence() must get the same gates incidence() has ────────────
   The cross-strata aggregation gate and the reference check were both wired for
   the transition side only, so on an identical model `incidence(infection)` was
   rejected (E280) while `prevalence(I)` compiled and ran, silently pooling every
   stratum; and a partial index produced a dangling `current_pop` that only the
   Rust runtime caught.                                                      ── *)

(* gh#494 sharpens this case. gh#478 established that camdlc, not the runtime,
   must reject it; which diagnostic it gave was not examined, and it was the
   wrong one. `prevalence(I[child])` on a 2-D `I` reported

     error[E503]: unknown compartment referenced: 'I_child'
      ┌─ …:10:15          ← `observations {`, not the `I[child]` on line 13
       = hint: check stratification / spelling against the compartments block

   naming the internal mangled partial name. The user wrote `I[child]` against
   `compartments { S, I }`; there is no `I_child` to spell-check, and the caret
   pointed at the enclosing block. The rate path, given the identical mistake,
   already produced E287 with the real identity and a precise span; the two
   paths share one check. *)
let prevalence_partial_index_src = {|
    time_unit = 'days
    dimensions { age = [child, adult]  patch = [north, south] }
    compartments { S, I }
    stratify(by = age)
    stratify(by = patch)
    parameters { beta : rate  rho : probability  k : positive }
    transitions {
      infection[a in age, p in patch] : S[a,p] --> I[a,p] @ beta * S[a,p]
    }
    observations {
      cases {
        columns       { time : time, cases : count }
        projected     = I[child]
        emit_schedule = every 7 'days
        cases ~ neg_binomial(mean = rho * projected, r = k)
      }
    }
    init { S[a in age, p in patch] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |}

let test_prevalence_partial_index_is_rejected_at_compile () =
  (* `I` here is 1-D in the surrounding fixtures, so this builds a 2-D case: a
     partial index names no cell. Must be caught by camdlc, not left for the
     runtime — and must name what the user wrote. *)
  compile_expect_error_code ~code:"E287"
    ~contains:"compartment 'I' has dimensions [age, patch]"
    prevalence_partial_index_src

(* The mangled name must be gone, not merely accompanied by a better error. *)
let test_gh494_projection_error_does_not_name_a_mangled_compartment () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh494" prevalence_partial_index_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E287 but compile succeeded"
  | Error e ->
    Alcotest.(check bool)
      (Printf.sprintf "no diagnostic names 'I_child', got: %s" e)
      false (contains_substring ~needle:"I_child" e)

(* And the caret lands on the `I[child]` index (line 14 of the source above),
   not on the `observations {` header (line 11) that the Validate-phase
   fallback used — Validate keys a reference error to its enclosing construct,
   because the name it reports does not exist anywhere with a loc. *)
let test_gh494_projection_error_is_located_at_the_index () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh494_loc" prevalence_partial_index_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E287 but compile succeeded"
  | Error e ->
    Alcotest.(check (option int))
      (Printf.sprintf "E287 is located at the projection head, got: %s" e)
      (Some 14) (line_of_code ~code:"E287" e)

let test_prevalence_full_index_still_compiles () =
  (* Positive control: a fully-indexed cell is the supported form. *)
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult]  patch = [north, south] }
    compartments { S, I }
    stratify(by = age)
    stratify(by = patch)
    parameters { beta : rate  rho : probability  k : positive }
    transitions {
      infection[a in age, p in patch] : S[a,p] --> I[a,p] @ beta * S[a,p]
    }
    observations {
      cases {
        columns       { time : time, cases : count }
        projected     = I[child, north]
        emit_schedule = every 7 'days
        cases ~ neg_binomial(mean = rho * projected, r = k)
      }
    }
    init { S[a in age, p in patch] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  match Compiler.compile ~name:"prev_full_idx" src with
  | Error e -> Alcotest.failf "fully-indexed prevalence should compile: %s" e
  | Ok m ->
    (match (List.hd m.Ir.observations).Ir.projection with
     | Ir.CurrentPop c -> Alcotest.(check string) "binds the cell" "I_child_north" c
     | _ -> Alcotest.fail "expected CurrentPop")

let test_prevalence_bare_unstratified_still_compiles () =
  (* Positive control: the gate is about stratified families. A bare prevalence
     on an unstratified compartment is the ordinary case and must not regress. *)
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { beta : rate  rho : probability  k : positive }
    transitions { infection : S --> I @ beta * S }
    observations {
      cases {
        columns       { time : time, cases : count }
        projected     = I
        emit_schedule = every 7 'days
        cases ~ neg_binomial(mean = rho * projected, r = k)
      }
    }
    init { S = 100  I = 1 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  match Compiler.compile ~name:"prev_bare_flat" src with
  | Error e -> Alcotest.failf "bare prevalence on unstratified should compile: %s" e
  | Ok m ->
    (match (List.hd m.Ir.observations).Ir.projection with
     | Ir.CurrentPop c -> Alcotest.(check string) "binds I" "I" c
     | _ -> Alcotest.fail "expected CurrentPop")

let test_prevalence_indexed_stream_still_compiles () =
  (* Positive control: an indexed stream whose projection is also indexed
     (`prevalence(I[a])`) resolves one cell per row, so nothing is pooled and
     the gate must not fire. Indexing the stream does not by itself make the
     projection per-stratum; the projection has to be indexed too. The bare
     family under an indexed header is the gh#677 case above. *)
  let src = stratified_age_seir_with_obs {|
    observations {
      prev[a in age] {
        columns       { time : time, age : dim, prev : count }
        projected     = I[a]
        emit_schedule = every 7 'days
        prev ~ neg_binomial(mean = projected, r = k)
      }
    }
  |} in
  match Compiler.compile ~name:"prev_indexed_stream" src with
  | Error e -> Alcotest.failf "indexed-stream prevalence should compile: %s" e
  | Ok _ -> ()

(* ── `prevalence(of = …, among = …)` (gh#478) ────────────────────────────────
   docs/dev/proposals/2026-07-31-aggregation-semantics.md §5.2, §9.
   `prevalence` is sugar for a division (`of / among`, same IR) plus a subset
   check (D2), a matched-collapse check (D3) and a refusal of flow reads (D4);
   the one- and multi-argument forms are refused with the migration in the
   diagnostic (D6). The D-numbers, also in the test names, are that proposal's
   items. ── *)

(* Every substring must appear in the payload of an error carrying [code]. *)
let d_expect_all ~code ~contains src =
  List.iter (fun c -> compile_expect_error_code ~code ~contains:c src) contains

let prev_age_src ?(lets = "") ?(header = "") ?(cols = "") ?(lik = "binomial(n = 100, p = projected)") projected =
  Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    dimensions { age = [child, adult] }
    stratify(by = age)
    let N_local[a in age] = S[a] + I[a] + R[a]
    %s
    parameters { beta : rate  gamma : rate }
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a] * sum(b in age, I[b] / N_local[b])
      recovery[a in age]  : I[a] --> R[a] @ gamma * I[a]
    }
    observations {
      prev%s {
        columns   { time : time, %sprev : count }
        projected = %s
        prev ~ %s
      }
    }
    init { S[child] = 990  S[adult] = 990  I[child] = 10  I[adult] = 10 }
    simulate { from = 0 'days  to = 30 'days }
  |} lets header cols projected lik

let prev_projection src =
  let m = compile_expect_ok src in
  ((List.hd m.Ir.observations).Ir.projection, m.Ir.bindings)

(* D1: the same resolution as the division, so the same IR. *)
let test_d1_prevalence_is_the_division () =
  let p_prev = prev_projection
      (prev_age_src "prevalence(of = I[child], among = N_local[child])")
  and p_div = prev_projection (prev_age_src "I[child] / N_local[child]") in
  Alcotest.(check bool) "prevalence(of, among) lowers exactly as of / among"
    true (p_prev = p_div);
  match fst p_prev with
  | Ir.DerivedExpr (Ir.BinOp { op = Ir.Div; _ }) -> ()
  | _ -> Alcotest.fail "expected a DerivedExpr division"

(* D2: a numerator outside its denominator. *)
let test_d2_numerator_outside_denominator_is_e357 () =
  compile_expect_error_code ~code:"E357" ~contains:"I_child"
    (prev_age_src "prevalence(of = I[child], among = S[child] + R[child])")

(* D2: a pinned-level mismatch. *)
let test_d2_pinned_level_mismatch_is_e357 () =
  compile_expect_error_code ~code:"E357" ~contains:"I_child"
    (prev_age_src "prevalence(of = I[child], among = N_local[adult])")

(* D2 is vacuous for a denominator that reads no cell — a constant here, a
   survey table or parameter in a real model (§5.2 "the limits, stated"). *)
let test_d2_cell_free_denominator_is_not_checked () =
  ignore (prev_projection (prev_age_src "prevalence(of = I[child], among = 1000.0)"))

(* D5: the subset check runs once per stream row and reports once per site,
   naming how many rows it fired on and the first. *)
let test_d5_subset_reports_once_per_site () =
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile ~name:"d5"
      (prev_age_src ~header:"[a in age]" ~cols:"age : dim, "
         "prevalence(of = I[a], among = N_local[child])") in
  Diagnostics.json_errors_mode := false;
  match r with
  | Ok _ -> Alcotest.fail "expected E357"
  | Error e ->
    Alcotest.(check int) "one E357 for the one site, not one per row" 1
      (count_substring ~needle:"\"code\":\"E357\"" e);
    if not (contains_substring ~needle:"on 1 of 2 stream rows" e) then
      Alcotest.failf "expected the row tally, got: %s" e;
    if not (contains_substring ~needle:"a = adult" e) then
      Alcotest.failf "expected the first affected binding, got: %s" e

let prev_age_patch_src projected =
  Printf.sprintf {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult]  patch = [north, south] }
    stratify(by = age)
    stratify(by = patch)
    let N[a in age, p in patch] = S[a, p] + I[a, p]
    parameters { beta : rate }
    transitions {
      infection[a in age, p in patch] : S[a, p] --> I[a, p] @ beta * S[a, p]
    }
    observations {
      prev {
        columns   { time : time, prev : count }
        projected = %s
        prev ~ binomial(n = 100, p = projected)
      }
    }
    init { S[a in age, p in patch] = 100  I[a in age, p in patch] = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} projected

(* D3: §2.7's second motivating case — numerator pooled over age, denominator
   over age and patch. The subset check passes it (every numerator cell is in
   the denominator), so only the collapse comparison catches it. *)
let test_d3_mismatched_collapse_is_e358 () =
  compile_expect_error_code ~code:"E358"
    ~contains:"collapses [age]; the denominator collapses [age, patch]"
    (prev_age_patch_src
       "prevalence(of = sum(a in age, I[a, north]), \
                   among = sum(a in age, sum(q in patch, N[a, q])))")

let test_d3_matched_collapse_compiles () =
  ignore (compile_expect_ok
    (prev_age_patch_src
       "prevalence(of = sum(a in age, I[a, north]), among = sum(a in age, N[a, north]))"))

(* The collapse comparison is a set: two parallel sums over one axis pool it
   once. Counting them as a multiset would refuse this correct proportion. *)
let test_d3_parallel_sums_over_one_axis_compile () =
  ignore (prev_projection (prev_age_src
    "prevalence(of = sum(a in age, I[a]) + sum(a in age, R[a]), \
                among = sum(a in age, N_local[a]))"))

(* The collapse is read through a `let`, so a pooled denominator held in a
   binding is not a false mismatch. *)
let test_d3_collapse_read_through_let () =
  ignore (prev_projection (prev_age_src
    ~lets:"let N_pool = sum(a in age, N_local[a])"
    "prevalence(of = sum(a in age, I[a]), among = N_pool)"))

(* D4: a flow read in `of`, directly and through a `let`. *)
let test_d4_flow_in_numerator_is_e359 () =
  compile_expect_error_code ~code:"E359" ~contains:"incidence(infection[child])"
    (prev_age_src
       "prevalence(of = incidence(infection[child]), among = N_local[child])")

let test_d4_flow_through_let_is_e359 () =
  compile_expect_error_code ~code:"E359" ~contains:"of = r"
    (prev_age_src ~lets:"let r = incidence(infection[child])"
       "prevalence(of = r, among = N_local[child])")

(* D2's `let` walk must terminate on a self-referential `let` (§16 item 4);
   E201 reports the cycle. *)
let test_d_cyclic_let_terminates () =
  match compile_bounded ~name:"d_cycle"
          (prev_age_src ~lets:"let loopy = loopy + 1.0"
             "prevalence(of = I[child], among = loopy)") with
  | None -> Alcotest.fail "compile did not terminate"
  | Some (Ok _) -> Alcotest.fail "expected E201"
  | Some (Error _) -> ()

(* D6: the removed forms carry the migration inline, spelled with the
   modeller's own operand. *)
let test_d6_single_argument_form_is_removed () =
  d_expect_all ~code:"E356"
    ~contains:["`prevalence(I[child])` was removed";
               "projected = I[child]";
               "prevalence(of = I[child], among = <denominator>)";
               "camdl docs language-changes"]
    (prev_age_src ~lik:"poisson(rate = projected)" "prevalence(I[child])")

let test_d6_multi_argument_form_is_removed () =
  d_expect_all ~code:"E356"
    ~contains:["projected = I[child] + R[child]";
               "prevalence(of = I[child] + R[child], among = <denominator>)"]
    (prev_age_src ~lik:"poisson(rate = projected)"
       "prevalence(I[child], R[child])")

(* The hint quotes the operand as written: on a `via erlang` compartment the
   lowering rewrites `E` to a sum over a generated stage axis, and that axis
   must not leak into the migration. *)
let test_d6_hint_quotes_the_surface_operand () =
  let src = {|
    time_unit = 'days
    compartments { S, E, I, R }
    parameters { beta : rate }
    transitions {
      infection : S --> E @ beta * S * I / (S + E + I + R)
      onset     : E --> I via erlang(stages = 3, mean = 4 'days)
      recovery  : I --> R @ 0.1 * I
    }
    observations {
      prev {
        columns   { time : time, prev : count }
        projected = prevalence(E)
        prev ~ poisson(rate = projected)
      }
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile ~name:"d6_staged" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Ok _ -> Alcotest.fail "expected E356"
  | Error e ->
    if not (contains_substring ~needle:"projected = E\\n" e) then
      Alcotest.failf "expected the bare operand back, got: %s" e;
    if contains_substring ~needle:"__" e then
      Alcotest.failf "the hint leaked a generated stage axis: %s" e

let test_d_missing_denominator_is_e250 () =
  compile_expect_error_code ~code:"E250" ~contains:"among"
    (prev_age_src "prevalence(of = I[child])")

let test_d_unknown_argument_is_e251 () =
  compile_expect_error_code ~code:"E251" ~contains:"'over'"
    (prev_age_src "prevalence(of = I[child], over = N_local[child])")

(* D7: the proportion is dimensionless, so a count-slot likelihood refuses it
   (E304) and a probability slot accepts it — the dimension change the
   language-changes entry calls out as a manual migration. *)
let test_d7_proportion_into_a_count_slot_is_e304 () =
  Compiler.no_dim_check := false;
  Fun.protect ~finally:(fun () -> Compiler.no_dim_check := true) (fun () ->
    compile_expect_error_code ~code:"E304" ~contains:"Poisson"
      (prev_age_src ~lik:"poisson(rate = projected)"
         "prevalence(of = I[child], among = N_local[child])");
    ignore (prev_projection (prev_age_src
      "prevalence(of = I[child], among = N_local[child])")))

(* ── The observation-boundary rule (gh#478) ──────────────────────────────────
   docs/dev/proposals/2026-07-31-aggregation-semantics.md §3, §10. Where a value is scored
   against data, pooling a declared population stratum by a bare name is E280
   unless the pooling is stated (`sum(I)`, `sum(a in age, I[a])`). Residence
   structure created by `via` may still be omitted; hand-rolled staging
   declared in `dimensions {}` is a population stratum. The tag lives on the
   `let` binding. Model dynamics are untouched. ── *)

let e_lets = "let N = S + I + R\n    let N_tot = sum(S + I + R)"

(* The reproduction: `projected = I` on an age-stratified model compiled clean
   and pooled both strata. *)
let test_e_bare_compartment_is_e280 () =
  compile_expect_error_code ~code:"E280"
    ~contains:"the bare name `I` pools 'I' over age"
    (prev_age_src ~lik:"poisson(rate = projected)" "I")

let test_e_bare_inside_a_proportion_is_e280 () =
  compile_expect_error_code ~code:"E280" ~contains:"`I` pools"
    (prev_age_src ~lets:e_lets "prevalence(of = I, among = N_tot)")

(* A bare name inside a binder sum is not stated: `sum(a in age, I[a] + R)`
   pools `R` silently (and counts it once per level). *)
let test_e_bare_inside_a_binder_sum_is_e280 () =
  compile_expect_error_code ~code:"E280" ~contains:"`R` pools"
    (prev_age_src ~lik:"poisson(rate = projected)" "sum(a in age, I[a] + R)")

(* The tag lives on the binding: `let N = S + I + R` pools by bare names, so
   reading it in a projection is E280 at the use, naming the binding. *)
let test_e_bare_pooling_let_is_e280 () =
  compile_expect_error_code ~code:"E280" ~contains:"`N` is a `let`"
    (prev_age_src ~lets:e_lets "prevalence(of = sum(I), among = N)")

(* The stated spellings compile, and `sum(I)` lowers exactly as the bare name
   did: the marker carries no arithmetic. *)
let test_e_stated_pooling_compiles_unchanged () =
  (match fst (prev_projection
                (prev_age_src ~lik:"poisson(rate = projected)" "sum(I)")) with
   | Ir.CurrentPopSum cs ->
     Alcotest.(check (list string)) "sum(I) is the total of I"
       ["I_child"; "I_adult"] cs
   | _ -> Alcotest.fail "expected CurrentPopSum, as bare I lowered");
  ignore (prev_projection (prev_age_src ~lik:"poisson(rate = projected)"
                             "sum(a in age, I[a])"));
  ignore (prev_projection (prev_age_src ~lets:e_lets
                             "prevalence(of = sum(I), among = N_tot)"));
  ignore (prev_projection (prev_age_src ~lets:e_lets
                             "prevalence(of = sum(I), among = sum(N))"))

(* `let N_tot = sum(S + I + R)` is the same binding IR as the bare body — the
   marker is gone before anything resolves. *)
let test_e_total_marker_leaves_no_trace_in_the_ir () =
  let m_bare = compile_expect_ok (prev_age_src ~lik:"poisson(rate = projected)"
                                    "I[child]") in
  let m_sum = compile_expect_ok (prev_age_src ~lik:"poisson(rate = projected)"
                                   "sum(I[child])") in
  Alcotest.(check bool) "sum(I[child]) lowers as I[child]" true
    ((List.hd m_bare.Ir.observations).Ir.projection
     = (List.hd m_sum.Ir.observations).Ir.projection)

(* §10's positive control: an indexed stream whose projection pools the
   stream's own axis by a bare name is E280, and the hint names the per-row
   form. *)
let test_e_indexed_stream_positive_control () =
  d_expect_all ~code:"E280"
    ~contains:["is indexed by age, but `I` names no stratum of 'I'";
               "`I[a]`"]
    (prev_age_src ~lets:e_lets ~header:"[a in age]" ~cols:"age : dim, "
       "prevalence(of = I, among = N)")

(* Hand-rolled staging declared in `dimensions {}` is a population stratum:
   public model structure is public (§3). *)
let hand_staged_src projected = Printf.sprintf {|
    time_unit = 'days
    compartments { S, E, I, R }
    dimensions { latent_stage = [e1, e2, e3] }
    stratify(by = latent_stage, only = [E])
    parameters { beta : rate  sigma : rate  gamma : rate  k : positive }
    transitions {
      infection : S --> E[e1] @ beta * S * I / (S + E + I + R)
      latent[(s, s_next) in consecutive(latent_stage)]
        : E[s] --> E[s_next] @ 3 * sigma * E[s]
      onset : E[e3] --> I @ 3 * sigma * E[e3]
      recovery : I --> R @ gamma * I
    }
    observations {
      latent_total {
        columns   { time : time, latent_total : count }
        projected = %s
        latent_total ~ neg_binomial(mean = projected, r = k)
      }
    }
    init { S = 990  E[e1] = 5  I = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} projected

let test_e_hand_rolled_staging_is_a_population_stratum () =
  compile_expect_error_code ~code:"E280" ~contains:"pools 'E' over latent_stage"
    (hand_staged_src "E");
  ignore (compile_expect_ok (hand_staged_src "sum(E)"))

(* Residence structure created by `via` may be omitted: `I` on a staged,
   otherwise unstratified compartment pools only its stages; `I[child]` on an
   age-stratified staged one pools only that stratum's stages. A bare `I` on
   the age-stratified one still pools a population stratum. *)
let via_src ~strat projected = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    %s
    parameters { beta : rate }
    transitions {
      infection%s : S%s --> I%s @ beta * S%s
      recovery%s  : I%s --> R%s via erlang(stages = 3, mean = 5 'days)
    }
    observations {
      prev {
        columns   { time : time, prev : count }
        projected = %s
        prev ~ poisson(rate = projected)
      }
    }
    init { S%s = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |}
    (if strat then "dimensions { age = [child, adult] }\n    stratify(by = age)" else "")
    (if strat then "[a in age]" else "") (if strat then "[a]" else "")
    (if strat then "[a]" else "") (if strat then "[a]" else "")
    (if strat then "[a in age]" else "") (if strat then "[a]" else "")
    (if strat then "[a]" else "") projected
    (if strat then "[a in age]" else "")

let test_e_residence_structure_may_be_omitted () =
  ignore (compile_expect_ok (via_src ~strat:false "I"));
  ignore (compile_expect_ok (via_src ~strat:true "I[child]"));
  ignore (compile_expect_ok (via_src ~strat:true "sum(I)"));
  compile_expect_error_code ~code:"E280" ~contains:"pools 'I' over age"
    (via_src ~strat:true "I")

(* The hint's spellings compile. *)
let test_e_hint_forms_compile () =
  compile_expect_error_code ~code:"E280" ~contains:"`sum(a in age, I[a])`"
    (prev_age_src ~lik:"poisson(rate = projected)" "I");
  ignore (compile_expect_ok (prev_age_src ~lik:"poisson(rate = projected)"
                               "sum(a in age, I[a])"))

(* Model dynamics are untouched: the fixture's force of infection reads bare
   names, and `let N = S + I + R` read only by a rate is not reported. *)
let test_e_dynamics_untouched () =
  ignore (compile_expect_ok (prev_age_src ~lets:e_lets
    "prevalence(of = I[child], among = N_local[child])"))

(* One diagnostic per bare site, decided per binding: a stream that states the
   total of `N` is clean, a stream reading `N` bare is reported, and which one
   comes first does not matter. *)
let test_e_let_tag_is_per_binding_not_per_use () =
  let src first second = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    dimensions { age = [child, adult] }
    stratify(by = age)
    let N = S + I + R
    parameters { beta : rate }
    transitions { infection[a in age] : S[a] --> I[a] @ beta * S[a] * I / N }
    observations {
      one {
        columns   { time : time, one : count }
        projected = %s
        one ~ poisson(rate = projected)
      }
      two {
        columns   { time : time, two : count }
        projected = %s
        two ~ poisson(rate = projected)
      }
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |} first second in
  List.iter (fun (a, b) ->
    Diagnostics.json_errors_mode := true;
    let r = Compiler.compile ~name:"e_tag" (src a b) in
    Diagnostics.json_errors_mode := false;
    match r with
    | Ok _ -> Alcotest.fail "expected E280 on the bare use"
    | Error e ->
      Alcotest.(check int) "exactly one E280, on the bare use" 1
        (count_substring ~needle:"\"code\":\"E280\"" e))
    [("sum(N)", "N"); ("N", "sum(N)")]

(* The removed `prevalence(I)` on a stratified model: dropping the call would
   be E280, so the migration names the stated total. *)
let test_e_removed_prevalence_hint_states_the_pooling () =
  d_expect_all ~code:"E356"
    ~contains:["projected = sum(I)";
               "prevalence(of = sum(I), among = <denominator>)"]
    (prev_age_src ~lik:"poisson(rate = projected)" "prevalence(I)")

(* The pooled-column form the gate directs the modeller to. It expands to the
   per-stratum CumulativeFlowSum, with the pooling stated.

   The reporting rate is not part of this expression: `incidence(...)` is
   head-position sugar, so `rho * sum(a in age, incidence(infection[a]))` is
   E100 (undeclared function), and E280's hint must not print that
   arithmetic-wrapped form. `rho` multiplies `projected` in the likelihood
   instead. *)
let test_incidence_explicit_sum_compiles_to_flow_sum () =
  let src = stratified_age_seir_with_obs {|
    observations {
      weekly_cases {
        columns       { time : time, weekly_cases : count }
        covers        = closing_at(time, 7 'days)
        projected  = sum(a in age, incidence(infection[a]))
        emit_schedule = every 7 'days
        weekly_cases ~ neg_binomial(mean = projected, r = k)
      }
    }
  |} in
  let m = compile_expect_ok src in
  match m.observations with
  | [obs] ->
    (match obs.projection with
     | Ir.CumulativeFlowSum names ->
       Alcotest.(check (list string))
         "explicit sum(a in age, incidence(infection[a])) expands to the per-stratum flow sum"
         ["infection_child"; "infection_adult"] names
     | Ir.CumulativeFlow name ->
       Alcotest.failf
         "expected CumulativeFlowSum over age strata; got CumulativeFlow(%s)" name
     | _ -> Alcotest.fail "expected CumulativeFlowSum projection")
  | _ -> Alcotest.fail "expected exactly one observation block"

(* ── Adding incidence terms into one column ───────────────────────────────
   docs/dev/proposals/2026-07-31-aggregation-semantics.md, the unit-weighted
   case. Two flows reported as one observed column — a national notification
   series that counts two routes, say. Unit-weighted addition needs no IR node
   of its own: the concatenated flow list lowers to `CumulativeFlowSum`.

   Asserted on the lowered projection, not on "it compiled": a walker that
   returned only the first term, or that silently dropped one, still compiles. *)
let test_incidence_addition_lowers_to_flow_sum () =
  let src = stratified_age_seir_with_obs {|
    observations {
      weekly_cases {
        columns       { time : time, weekly_cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection[child]) + incidence(infection[adult])
        emit_schedule = every 7 'days
        weekly_cases ~ neg_binomial(mean = projected, r = k)
      }
    }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).projection with
  | Ir.CumulativeFlowSum names ->
    Alcotest.(check (list string))
      "both addends, in source order"
      ["infection_child"; "infection_adult"] names
  | Ir.CumulativeFlow name ->
    Alcotest.failf "expected CumulativeFlowSum over both addends; \
                    got CumulativeFlow(%s) — a term was dropped" name
  | _ -> Alcotest.fail "expected CumulativeFlowSum projection"

(* Addition composes with the family sum: `sum(...) + incidence(...)` flattens
   into one flow list rather than nesting, because the two spellings are the
   same object — a set of flows accumulated over the stream's interval. *)
let test_incidence_addition_flattens_with_family_sum () =
  let src = stratified_age_seir_with_obs {|
    observations {
      weekly_cases {
        columns       { time : time, weekly_cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = sum(a in age, incidence(infection[a])) + incidence(recovery[child])
        emit_schedule = every 7 'days
        weekly_cases ~ neg_binomial(mean = projected, r = k)
      }
    }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).projection with
  | Ir.CumulativeFlowSum names ->
    Alcotest.(check (list string))
      "family sum flattened, then the extra flow appended"
      ["infection_child"; "infection_adult"; "recovery_child"] names
  | _ -> Alcotest.fail "expected a flattened CumulativeFlowSum"

(* gh#678. A flow union must be disjoint. The check runs on concrete names,
   after the stream's binder is substituted and named indices are normalized,
   because that is the only point at which two different-looking terms are
   visibly one transition. The nastiest shape is an indexed stream where one
   term uses the binder and the other pins a level: the collision lands on one
   row and the others stay correct, so half the fitted series looks fine.

   This is not the spec §13 case. §13 preserves multiplicity in a state
   expression — `I[child] + I[child]` is identical source text, visibly
   deliberate, and doubling a stock is expressible arithmetic. A flow is not a
   value in the expression language, so a repeated flow in a unit-weighted
   union has no reading other than a mistake. State keeps multiplicity; flow
   unions must be disjoint. *)
let test_flow_union_rejects_binder_collision () =
  compile_expect_error_code ~code:"E342" ~contains:"twice"
    (stratified_age_seir_with_obs {|
      observations {
        cases[a in age] {
          columns       { time : time, age : dim, cases : count }
          covers        = closing_at(time, 7 'days)
          projected     = incidence(infection[a]) + incidence(infection[child])
          emit_schedule = every 7 'days
          cases ~ neg_binomial(mean = projected, r = k)
        }
      }
    |})

(* The same collision reached by named-index normalization rather than binder
   substitution: named indices are put into declared order and lose their
   labels when the reference is resolved, so these are one flow. *)
let test_flow_union_rejects_named_index_collision () =
  compile_expect_error_code ~code:"E342" ~contains:"twice"
    (stratified_age_seir_with_obs {|
      observations {
        cases {
          columns       { time : time, cases : count }
          covers        = closing_at(time, 7 'days)
          projected     = incidence(infection[age = child]) + incidence(infection[child])
          emit_schedule = every 7 'days
          cases ~ neg_binomial(mean = projected, r = k)
        }
      }
    |})

(* The disjoint case must keep compiling — the check must not fire on two
   genuinely different flows that happen to share a stratum. *)
let test_flow_union_allows_distinct_flows_same_stratum () =
  let src = stratified_age_seir_with_obs {|
    observations {
      cases[a in age] {
        columns       { time : time, age : dim, cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection[a]) + incidence(recovery[a])
        emit_schedule = every 7 'days
        cases ~ neg_binomial(mean = projected, r = k)
      }
    }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).projection with
  | Ir.CumulativeFlowSum names ->
    Alcotest.(check (list string)) "both distinct flows on the child row"
      ["infection_child"; "recovery_child"] names
  | _ -> Alcotest.fail "expected CumulativeFlowSum"

(* A weighted term is a different object: the IR has no weighted flow sum, so
   it is refused by name (E341). Falling through to the generic expression
   resolver would surface it as `E100: undeclared function 'incidence'`, whose
   hint tells the reader to declare it in `forcing { }`, advice that cannot
   work for a construct they were using correctly two lines above. *)
let test_weighted_incidence_is_named_not_e100 () =
  compile_expect_error_code ~code:"E341" ~contains:"not a sum of flows"
    (stratified_age_seir_with_obs {|
      observations {
        weekly_cases {
          columns       { time : time, weekly_cases : count }
          covers        = closing_at(time, 7 'days)
          projected     = rho_a[child] * incidence(infection[child])
          emit_schedule = every 7 'days
          weekly_cases ~ neg_binomial(mean = projected, r = k)
        }
      }
    |})

(* Mixing a flow with an instant state read has no single temporal kind — the
   flow accumulates over the interval and the state read is sampled at the
   instant — so it is refused rather than silently picking one. *)
let test_incidence_mixed_with_state_is_named () =
  compile_expect_error_code ~code:"E341" ~contains:"not a sum of flows"
    (stratified_age_seir_with_obs {|
      observations {
        weekly_cases {
          columns       { time : time, weekly_cases : count }
          covers        = closing_at(time, 7 'days)
          projected     = incidence(infection[child]) + I[child]
          emit_schedule = every 7 'days
          weekly_cases ~ neg_binomial(mean = projected, r = k)
        }
      }
    |})

(* The pooled-column form the E280 hint directs the modeller to must compile on
   a family stratified over 2+ dimensions, which needs nested sums:
   `sum(a in age, sum(p in patch, incidence(tr[a, p])))`. An explicit-sum arm
   that peels only one `ESum` leaves the inner `sum`, not an `EFuncCall`, and the
   whole projection falls through to the generic expression resolver, where
   `incidence` is not a declared function: E100. On a multi-dimensional
   family, E280 would then reject the bare form while every pooled alternative
   was inexpressible. *)
let test_incidence_nested_sum_over_two_dims_compiles_to_flow_sum () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult]  patch = [north, south] }
    stratify(by = age)
    stratify(by = patch)
    parameters { beta : rate  rho : probability }
    transitions {
      infection[a in age, p in patch] : S[a,p] --> I[a,p] @ beta * S[a,p]
    }
    observations {
      cases {
        columns   { time : time, cases : count }
        covers    = closing_at(time, 1 'days)
        projected = sum(a in age, sum(p in patch, incidence(infection[a, p])))
        cases ~ poisson(rate = rho * projected)
      }
    }
    init { S[a in age, p in patch] = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  match Compiler.compile ~name:"inc_nested_sum" src with
  | Error e ->
    Alcotest.failf "nested sum over two dims is the only pooled form E280 can \
                    direct a 2-D family to; it must compile. Got: %s" e
  | Ok m ->
    (match (List.hd m.Ir.observations).Ir.projection with
     | Ir.CumulativeFlowSum names ->
       Alcotest.(check (list string))
         "pools all four (age × patch) flow cells"
         ["infection_child_north"; "infection_child_south";
          "infection_adult_north"; "infection_adult_south"] names
     | _ -> Alcotest.fail "expected CumulativeFlowSum over the 4 cells")

(* gh#488: an unknown dimension in a reduction silently evaluates to 0.0.
   `dim_values` returns [] for a name that is not in the registry, which
   `resolve_expr`'s ESum arm cannot distinguish from a `where` guard that
   excluded every level — and an empty sum is legitimately zero. So a typo in a
   dimension name deletes the whole term.

   In a force of infection that removes transmission entirely: the model
   compiles, runs, and produces a flat epidemic that looks like a real result.

   The silence is expression-shape-dependent, which is worse than uniform
   silence — dividing by a population makes the folded zero trip E300 by
   accident, while dividing by a literal is completely silent. Neither names the
   undeclared dimension, so a modeller cannot rely on the accidental catch.

   The code is E263, which carries the sentence "'X' is not a declared
   dimension" in index position. Same root cause, different syntactic position:
   the span and the wording carry which one, and a second code for one mistake
   is what "prefer the error closest to the actual mistake" argues against.
   E260–E276 has no free number adjacent to the `sum` family either. *)
let unknown_reduction_dim_src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate }
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a] * sum(b in aeg, I[b]) / 100.0
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |}

let test_unknown_dimension_in_sum_is_rejected () =
  compile_expect_error_code ~code:"E263"
    ~contains:"'aeg' is not a declared dimension" unknown_reduction_dim_src

(* The diagnostic must point at the binder, which `ESum`'s per-binder `loc`
   makes possible. Asserting the line pins that the check reads
   that loc rather than falling back to `no_loc` — an unlocated error here would
   still satisfy the message assertion above. *)
let test_unknown_dimension_in_sum_is_located () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh488_loc" unknown_reduction_dim_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E263 but compile succeeded"
  | Error e ->
    (* The `sum(b in aeg, …)` binder is on line 8 of the source above. *)
    Alcotest.(check bool)
      (Printf.sprintf "E263 is located on the binder's line, got: %s" e)
      true (contains_substring ~needle:"\"line\":8" e)

(* The binder check replaces the downstream E263 rather than adding a second diagnostic for
   one mistake: resolution stops at the binder, so the body is never resolved
   and the stride-site E263 that `C[a,b]` would otherwise raise never fires.
   Without that, one typo yields two errors pointing at different tokens. *)
let test_unknown_reduction_dim_reports_once () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate }
    tables { C[a: age, b: age] : positive = [[1.0,2.0],[3.0,4.0]] }
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a] * sum(b in aeg, C[a,b] * I[b]) / 100.0
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh488_once" src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E263 but compile succeeded"
  | Error e ->
    (* One `"code":"E263"` payload per emitted diagnostic. *)
    let rec count_codes from acc =
      let needle = "\"code\":\"E263\"" in
      let n = String.length needle in
      if from + n > String.length e then acc
      else if String.sub e from n = needle then count_codes (from + n) (acc + 1)
      else count_codes (from + 1) acc
    in
    Alcotest.(check int)
      (Printf.sprintf "exactly one E263 for one typo, got: %s" e)
      1 (count_codes 0 0)

(* ── A declaration binder over an undeclared dimension (gh#488) ─────────────
   The same typo as above in a declaration's index binder,
   `infection[a in aeg]`, produced a mangled name:

     error[E100]: undeclared name 'I_a'
      7│   infection[a in aeg] : S[a] --> I[a] @ beta * S[a] * I[a]
       │                                                       ~~~^
     error[E100]: undeclared name 'S_a'

   `cartesian_product` drops an axis with no levels, so the declaration
   expanded as if it were unindexed, `a` was never bound, and `S[a]` mangled
   to the literal `S_a` — an identifier the user never wrote, and one they
   cannot act on. Two errors, neither naming the typo.

   The check goes at `cartesian_product`, the one place that sees every index
   binder of every construct that carries one, and it returns no
   instantiations so the body is never resolved, which is what makes the
   E263 replace the E100s rather than join them. *)
let undeclared_binder_dim_src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate in [0,2] }
    transitions {
      infection[a in aeg] : S[a] --> I[a] @ beta * S[a] * I[a]
    }
    init { S[child]=99 I[child]=1 S[adult]=100 }
    simulate { from = 0 'days to = 10 'days }
  |}

let test_a6_undeclared_binder_dim_is_rejected () =
  compile_expect_error_code ~code:"E263"
    ~contains:"'aeg' is not a declared dimension" undeclared_binder_dim_src

(* The mangled names must be gone, not merely accompanied by a better error —
   they are the whole complaint. *)
let test_a6_no_mangled_name_survives () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"a6" undeclared_binder_dim_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E263 but compile succeeded"
  | Error e ->
    Alcotest.(check bool)
      (Printf.sprintf "no diagnostic names 'S_a' or 'I_a', got: %s" e)
      false (contains_substring ~needle:"S_a" e
             || contains_substring ~needle:"I_a" e)

(* The worse face of the same hole, and the reason this is a narrowing rather
   than a message fix. When the body never mentions the binder, dropping the
   axis produced no E100 at all: the model compiled clean and expanded to one
   transition where the author asked for a family.

     $ camdlc check a6_silent.camdl
       ✓ no errors, 0 warnings
     $ camdlc a6_silent.camdl | jq '.model.transitions[].name'
       "infection"                       ← not infection_child, infection_adult

   A stratified model quietly running one unstratified transition is exactly
   the plausible-looking wrong answer the project treats as the worst outcome.
   No diagnostic anywhere. *)
let test_a6_silently_unstratified_family_is_rejected () =
  compile_expect_error_code ~code:"E263"
    ~contains:"'aeg' is not a declared dimension" {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    parameters { beta : rate in [0,2] }
    transitions {
      infection[a in aeg] : S --> I @ beta * S
    }
    init { S = 99 I = 1 }
    simulate { from = 0 'days to = 10 'days }
  |}

(* The seam is shared, so a construct other than `transitions` must be covered
   by the same check — `init` here. A transition-only fix would pass the two
   cases above and leave every other binder site as it was. *)
let test_a6_covers_other_index_binders () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate in [0,2] }
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a] * I[a]
    }
    init { S[a in aeg] = 100  I[child] = 1 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E263"
    ~contains:"'aeg' is not a declared dimension" src

(* Negative control: the ordinary declared-axis case must still expand. The
   check keys on "not declared" (`dim_values … = None`), never on "no levels" —
   a declared axis that happens to have none is a different condition and
   drops out of the product. *)
let test_a6_declared_dimension_still_compiles () =
  ignore (compile_expect_ok {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate in [0,2] }
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a] * I[a]
    }
    init { S[a in age] = 100  I[child] = 1 }
    simulate { from = 0 'days to = 10 'days }
  |})

(* The observation-projection path resolves `sum(...)` in its own walk
   (`explicit_incidence_sum`), not through `resolve_expr`, so it needs the same
   check or gh#488 survives in the position where it does the most damage.
   An undeclared axis there yielded `projection = DerivedExpr (Const 0.0)` —
   indistinguishable in the IR from a legitimate empty restricted sum — so
   every observation is scored against an expected count of zero:

     sum(b in age, incidence(infection[b]))   → cumulative_flow_sum [child; adult]
     sum(b in aeg, incidence(infection[b]))   → derived_expr {const 0.0}

   with no diagnostic on either. *)
let test_unknown_dimension_in_projection_sum_is_rejected () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate  rho : probability  k : positive }
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a]
    }
    observations {
      cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = sum(b in aeg, incidence(infection[b]))
        emit_schedule = every 7 'days
        cases ~ neg_binomial(mean = rho * projected, r = k)
      }
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E263"
    ~contains:"'aeg' is not a declared dimension" src

(* Positive control: the same projection over the declared axis must still
   compile, and must still lower to the flow sum rather than to a zero. *)
let test_declared_dimension_in_projection_sum_compiles () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate  rho : probability  k : positive }
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a]
    }
    observations {
      cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = sum(b in age, incidence(infection[b]))
        emit_schedule = every 7 'days
        cases ~ neg_binomial(mean = rho * projected, r = k)
      }
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  match Compiler.compile ~name:"proj_ok" src with
  | Error e -> Alcotest.failf "a declared reduction axis must stay legal: %s" e
  | Ok m ->
    let j = Yojson.Safe.to_string (Serde.model_to_json m) in
    Alcotest.(check bool)
      "projection is the flow sum, not a folded zero"
      true (contains_substring ~needle:"cumulative_flow_sum" j)

(* The empty-domain case that is legitimate must keep compiling: a `where`
   guard may exclude every level, and an empty sum is zero. Only an unknown
   dimension is an error. *)
let test_empty_guard_domain_still_compiles () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate }
    transitions {
      infection[a in age] : S[a] --> I[a]
        @ beta * S[a] * (1.0 + sum(b in age where b == a, 0.0))
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  match Compiler.compile ~name:"empty_guard" src with
  | Error e -> Alcotest.failf "a guard that prunes the domain must stay legal: %s" e
  | Ok _ -> ()

(* A `where` predicate on an explicit aggregation sum prunes the domain — that
   is what it means everywhere else in the language (`resolve_expr`'s ESum arm
   filters `dim_values` through `eval_guard` before summing). A projection
   dispatch that matched the guard slot with `_` and enumerated the dimension's
   full level list gave a modeller who restricted the sum to a subset of strata
   the total over every stratum, scored against their subset data, with the
   excess absorbed into the reporting rate: same syntax, two meanings, no
   diagnostic. *)
let test_incidence_sum_honours_where_guard () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate  rho : probability }
    transitions { infection[a in age] : S[a] --> I[a] @ beta * S[a] }
    observations {
      cases {
        columns   { time : time, cases : count }
        covers    = closing_at(time, 1 'days)
        projected = sum(a in age where a == child, incidence(infection[a]))
        cases ~ poisson(rate = rho * projected)
      }
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  match Compiler.compile ~name:"inc_where" src with
  | Error e -> Alcotest.failf "restricted aggregation sum should compile: %s" e
  | Ok m ->
    (match (List.hd m.Ir.observations).Ir.projection with
     | Ir.CumulativeFlow "infection_child" -> ()
     | Ir.CumulativeFlowSum names ->
       Alcotest.failf
         "`where a == child` was ignored — projection pooled %s; a restricted \
          sum must name only the surviving levels" (String.concat ", " names)
     | _ -> Alcotest.fail "expected the single surviving flow")

(* Positional-indexed incidence pins a single stratum (not a sum). Guards
   against over-eagerly summing when the user named a stratum. *)
let test_incidence_positional_indexed_pins_one_stratum () =
  let src = stratified_age_seir_with_obs {|
    observations {
      child_cases {
        columns       { time : time, child_cases : count }
        covers        = closing_at(time, 7 'days)
        projected  = incidence(infection[child])
        emit_schedule = every 7 'days
        child_cases ~ neg_binomial(mean = projected, r = k)
      }
    }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).projection with
  | Ir.CumulativeFlow "infection_child" -> ()
  | Ir.CumulativeFlowSum _ ->
    Alcotest.fail "indexed incidence must not sum over strata"
  | Ir.CumulativeFlow other ->
    Alcotest.failf "expected CumulativeFlow infection_child, got CumulativeFlow %s" other
  | _ -> Alcotest.fail "expected CumulativeFlow projection"

(* ── gh#669: `incidence(a, b)` discarded every argument after the first ──────
   `incidence(...)` names exactly one flow, but the argument was read with
   `List.assoc_opt ""`, which returns the first positional argument. Every
   later one vanished: `incidence(die_community, die_facility)` compiled clean
   (exit 0, no diagnostic) to `CumulativeFlow "die_community"` and the model
   fitted a likelihood against half its death stream.

   The mistake is reachable rather than theoretical because the sibling head
   `prevalence(R, D)` legitimately sums its positional arguments
   (docs/camdl-run-spec.md §14.1), so a modeller who learns the convention on
   one head and applies it to the other got silence.

   The multi-argument form is rejected (E203), not reinterpreted as a sum; a
   union of flows is written with `+`. *)

let gh669_two_death_flows_src = {|
    time_unit = 'days
    compartments { S, I, C, M }
    parameters { beta : rate  mu_c : rate  mu_f : rate }
    transitions {
      infection     : S --> I @ beta * S
      die_community : I --> M @ mu_c * I
      die_facility  : C --> M @ mu_f * C
    }
    observations {
      deaths {
        columns   { time : time, deaths : count }
        projected = incidence(die_community, die_facility)
        deaths ~ poisson(rate = projected)
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |}

(* A keyword argument is dropped as silently as a second positional one was.
   `incidence` accepts no keyword arguments, so `incidence(recovery, foo = 1)`
   both looks like it configures something and configures nothing. Same bug
   class as the multi-argument drop above: the arity check counts positionals,
   so a keyword rides along unexamined. E251 is the existing
   unknown-keyword-argument code. *)
let gh669_incidence_keyword_src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate }
    transitions {
      infection : S --> I @ beta * S
      recovery  : I --> R @ gamma * I
    }
    observations {
      cases {
        columns   { time : time, cases : count }
        covers    = closing_at(time, 1 'days)
        projected = incidence(recovery, foo = 1)
        cases ~ poisson(rate = projected)
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |}

let test_gh669_incidence_keyword_argument_is_rejected () =
  compile_expect_error_code ~code:"E251"
    ~contains:"foo" gh669_incidence_keyword_src

let test_gh669_incidence_several_flows_is_rejected () =
  compile_expect_error_code ~code:"E203"
    ~contains:"die_facility" gh669_two_death_flows_src

(* The diagnostic has to name the flows that were being dropped — that is the
   whole content of the mistake. A message that said only "too many arguments"
   would leave the modeller to work out which of them the compiler had been
   reading. *)
let test_gh669_incidence_several_flows_names_every_flow () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh669_names" gh669_two_death_flows_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E203 but compile succeeded"
  | Error e ->
    List.iter (fun needle ->
      Alcotest.(check bool)
        (Printf.sprintf "diagnostic names %S, got: %s" needle e)
        true (contains_substring ~needle e))
      ["die_community"; "die_facility"]

(* And it points at the projection the modeller wrote (line 13 of the source
   above), not at the enclosing `observations {` header. *)
let test_gh669_incidence_several_flows_is_located_at_the_projection () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh669_loc" gh669_two_death_flows_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E203 but compile succeeded"
  | Error e ->
    Alcotest.(check (option int))
      (Printf.sprintf "E203 is located at the projection, got: %s" e)
      (Some 13) (line_of_code ~code:"E203" e)

(* The hint must name a form that compiles; this test checks that it offers the
   explicit cross-stratum sum, `sum(...)`, for flows that are strata of one
   family. *)
let test_gh669_incidence_several_flows_hint_names_a_working_form () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh669_hint" gh669_two_death_flows_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E203 but compile succeeded"
  | Error e ->
    Alcotest.(check bool)
      (Printf.sprintf "hint offers the explicit cross-stratum sum, got: %s" e)
      true (contains_substring ~needle:"sum(" e)

(* Zero positional arguments used to produce the sentinel name `"?"`, which
   surfaced downstream as `E507: unknown transition referenced in observation:
   '?'` located at the `observations {` header — a diagnostic naming nothing
   the modeller wrote. It mirrors `prevalence()`, which E250s at the head. *)
let gh669_no_argument_src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate }
    transitions {
      infection : S --> I @ beta * S
      recovery  : I --> R @ gamma * I
    }
    observations {
      cases {
        columns   { time : time, cases : count }
        projected = incidence()
        cases ~ poisson(rate = projected)
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |}

let test_gh669_incidence_with_no_argument_is_rejected () =
  compile_expect_error_code ~code:"E250"
    ~contains:"needs a transition" gh669_no_argument_src

let test_gh669_no_argument_diagnostic_does_not_name_the_sentinel () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh669_sentinel" gh669_no_argument_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E250 but compile succeeded"
  | Error e ->
    Alcotest.(check bool)
      (Printf.sprintf "no diagnostic names the '?' sentinel, got: %s" e)
      false (contains_substring ~needle:"'?'" e)

(* A bare, un-indexed `incidence(tr)` naming a stratified family under an
   indexed stream reaches the single-positional arm and is expanded as a family
   — so it is diagnosed by the aggregation rule (E280, gh#677), not mistaken
   for a missing or extra argument (E250 / E203). Before gh#677 this compiled
   to `CumulativeFlowSum` over the family's cells on every row. *)
let test_gh669_bare_incidence_on_family_reaches_the_aggregation_rule () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate  rho : probability }
    transitions { infection[a in age] : S[a] --> I[a] @ beta * S[a] }
    observations {
      cases[a in age] {
        columns   { time : time, age : dim, cases : count }
        covers    = closing_at(time, 1 'days)
        projected = incidence(infection)
        cases ~ poisson(rate = rho * projected)
      }
    }
    init { S[a in age] = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E280"
    ~contains:"would be scored against the sum of all 2 strata" src

(* ── Projection dispatch: every state shape must lower, or diagnose ────────
   A state projection dispatched on the shape of its expression
   (`EIdent` / `EIndex`) sends every other shape to a catch-all that emits the
   sentinel name `"?"`, which then fails the reference check as
   `E503: unknown compartment referenced: '?'` — a diagnostic that names nothing
   the user wrote. Three distinct shapes reach a state projection, and all three
   are legitimate models:

     · `via erlang` rewrites a reference to `ESum` (sum_staged_refs)
     · `via hyper_erlang` rewrites it to an `EBinOp` Add-chain (sum_hyper_refs)
     · a user-written arithmetic projection, e.g. `projected = Y1[a] + Y2[a]`

   Each must resolve as an ordinary expression.  *)

let staged_and_stratified_seir obs_block =
  (* `E` is both user-stratified (age) and staged (`via erlang`), so its
     dimension vector is [age, __onset_stage] — the mixed case. *)
  {|
    time_unit = 'days
    compartments { S, E, I, R }
    dimensions { age = [child, adult] }
    stratify(by = age)
    let N_local[a in age] = S[a] + E[a] + I[a] + R[a]
    parameters { beta : rate  sigma : rate  gamma : rate
                 rho : probability  k : positive }
    transitions {
      infection[a in age] : S[a] --> E[a] @ beta * S[a] * I[a] / N_local[a]
      onset[a in age]     : E[a] --> I[a] via erlang(stages = 3, rate = sigma)
      recovery[a in age]  : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[child] = 4990  S[adult] = 5000  I[child] = 10 }
    simulate { from = 0 'days  to = 50 'days }
  |} ^ obs_block

(* gh#478: `projected = E[child]` on a compartment that is both user-stratified
   and staged. This is not a partial index — `[child]` names every reportable
   dimension; the staging pass has rewritten the argument to
   `sum(s in __onset_stage, E[child, s])`, an `ESum`. It must lower to the sum
   over that stratum's three stages. *)
let test_prevalence_indexed_cell_on_staged_stratified_compartment () =
  let src = staged_and_stratified_seir {|
    observations {
      child_prev {
        columns       { time : time, child_prev : count }
        projected     = E[child]
        emit_schedule = every 7 'days
        child_prev ~ neg_binomial(mean = rho * projected, r = k)
      }
    }
  |} in
  match Compiler.compile ~name:"prev_staged_cell" src with
  | Error e ->
    Alcotest.failf "projected = E[child] on a staged+stratified E should \
                    compile (stages pool); got: %s" e
  | Ok m ->
    let names = match (List.hd m.Ir.observations).Ir.projection with
      | Ir.CurrentPopSum ns -> ns
      | Ir.CurrentPop n -> [n]
      | Ir.DerivedExpr (Ir.PopSum ns) -> ns
      | _ -> Alcotest.fail "expected a pooled state projection over the stages"
    in
    Alcotest.(check (list string))
      "pools exactly the child stratum's three onset stages"
      ["E_child_s1"; "E_child_s2"; "E_child_s3"] names

(* gh#487: the same catch-all, reached by `via hyper_erlang`, whose lowering
   builds an `EBinOp` Add-chain rather than an `ESum`. A fix that pattern-matches
   the `ESum` shape leaves this one broken — hence the shape-agnostic fix. *)
let test_prevalence_bare_on_hyper_erlang_pools_branch_stages () =
  let src = {|
    time_unit = 'days
    compartments { S, E, I, R, D }
    parameters { beta : rate  sigma : rate  cfr : probability
                 rho : probability  k : positive }
    transitions {
      infection : S --> E @ beta * S * I / (S + E + I + R)
      onset     : E --> I @ sigma * E
      outcome   : I via hyper_erlang(
        branch(label = fatal,   weight = cfr, stages = 3, mean =  8 'days, to = D),
        branch(label = recover,               stages = 3, mean = 12 'days, to = R)
      )
    }
    observations {
      prev {
        columns       { time : time, prev : count }
        projected     = I
        emit_schedule = every 7 'days
        prev ~ neg_binomial(mean = rho * projected, r = k)
      }
    }
    init { S = 990  E = 0  I = 10 }
    simulate { from = 0 'days  to = 50 'days }
  |} in
  match Compiler.compile ~name:"prev_hyper" src with
  | Error e ->
    Alcotest.failf "gh#487: a bare state projection on a hyper_erlang-staged \
                    compartment must pool its branch stages, not E503 on '?'; \
                    got: %s" e
  | Ok m ->
    (* Whatever the IR shape, the diagnostic sentinel must be gone and every
       branch-stage cell must appear. *)
    let json = Yojson.Safe.to_string
        (Serde.projection_to_json (List.hd m.Ir.observations).Ir.projection) in
    if contains_substring ~needle:"?" json then
      Alcotest.failf "projection still carries the '?' sentinel: %s" json;
    List.iter (fun cell ->
        if not (contains_substring ~needle:cell json) then
          Alcotest.failf "expected branch-stage cell %s in projection: %s" cell json)
      ["I__fatal__1"; "I__fatal__3"; "I__recover__1"; "I__recover__3"]

(* An arithmetic projection is the third shape. It is the form the committed
   fixture `docs/dev/proposals/fixtures/garki_post_proposal.camdl` uses. *)
let test_prevalence_arithmetic_argument_resolves_as_expression () =
  let src = {|
    time_unit = 'days
    compartments { S, Y1, Y2, R }
    parameters { beta : rate  r1 : rate  r2 : rate
                 rho : probability  k : positive }
    transitions {
      infection : S  --> Y1 @ beta * S * Y1 / 1000.0
      prog      : Y1 --> Y2 @ r1 * Y1
      clear     : Y2 --> R  @ r2 * Y2
    }
    observations {
      prev {
        columns       { time : time, prev : count }
        projected     = Y1 + Y2
        emit_schedule = every 7 'days
        prev ~ neg_binomial(mean = rho * projected, r = k)
      }
    }
    init { S = 990  Y1 = 10 }
    simulate { from = 0 'days  to = 50 'days }
  |} in
  match Compiler.compile ~name:"prev_arith" src with
  | Error e ->
    Alcotest.failf "projected = Y1 + Y2 must resolve as an expression; got: %s" e
  | Ok m ->
    let json = Yojson.Safe.to_string
        (Serde.projection_to_json (List.hd m.Ir.observations).Ir.projection) in
    if contains_substring ~needle:"?" json then
      Alcotest.failf "projection still carries the '?' sentinel: %s" json;
    List.iter (fun cell ->
        if not (contains_substring ~needle:cell json) then
          Alcotest.failf "expected %s in projection: %s" cell json)
      ["Y1"; "Y2"]

(* Named-indexed incidence pins the named dimension, order-independent. *)
let test_incidence_named_indexed_pins_one_stratum () =
  let src = stratified_age_seir_with_obs {|
    observations {
      adult_cases {
        columns       { time : time, adult_cases : count }
        covers        = closing_at(time, 7 'days)
        projected  = incidence(infection[age = adult])
        emit_schedule = every 7 'days
        adult_cases ~ neg_binomial(mean = projected, r = k)
      }
    }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).projection with
  | Ir.CumulativeFlow "infection_adult" -> ()
  | _ -> Alcotest.fail "expected CumulativeFlow infection_adult for named index"

(* Unstratified incidence: exactly one flow. *)
let test_incidence_unstratified () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta  : rate in [0.001, 2.0]
      gamma : rate in [0.01, 1.0]
      k     : real in [1.0, 100.0]
    }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 1 'days)
        projected  = incidence(infection)
        emit_schedule = every 1 'days
        cases ~ neg_binomial(mean = projected, r = k)
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).projection with
  | Ir.CumulativeFlow "infection" -> ()
  | Ir.CumulativeFlowSum _ ->
    Alcotest.fail "unstratified incidence must stay a single CumulativeFlow"
  | _ -> Alcotest.fail "expected CumulativeFlow infection on unstratified transition"

(* Defect A' (gh#164/#165): a let-bound bare identifier in `projected`
   must inline the let body (a DerivedExpr), not fall through to a dangling
   CumulativeFlow. `projected = I_total` with `let I_total = I[child] +
   I[adult]` resolves to a state expression over the expanded compartments. *)
let test_let_bound_projection_inlines () =
  let src = stratified_age_seir_with_obs {|
    let I_total = I[child] + I[adult]
    observations {
      prevalence_total {
        columns       { time : time, prevalence_total : count }
        projected  = I_total
        emit_schedule = every 7 'days
        prevalence_total ~ neg_binomial(mean = projected, r = k)
      }
    }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).projection with
  | Ir.DerivedExpr e ->
    (* The let body I[child] + I[adult] resolves to a sum over the two
       expanded infectious compartments. Accept either the normalized
       PopSum form or an Add over the two Pops — both denote the same
       sum; what the test pins is that it is not a dangling
       CumulativeFlow. *)
    let comps =
      let acc = ref [] in
      let rec walk = function
        | Ir.Pop c -> acc := c :: !acc
        | Ir.PopSum cs -> List.iter (fun c -> acc := c :: !acc) cs
        | Ir.BinOp { left; right; _ } -> walk left; walk right
        | _ -> ()
      in
      walk e; List.sort compare !acc
    in
    Alcotest.(check (list string))
      "let-bound projection inlines to a sum over the expanded compartments"
      ["I_adult"; "I_child"] comps
  | Ir.CumulativeFlow name ->
    Alcotest.failf
      "let-bound projection must inline, not emit CumulativeFlow(%s)" name
  | _ -> Alcotest.fail "expected DerivedExpr for let-bound projection"

(* ── Likelihood keyword-argument parsing ──────────────────────────────────
   `rate` is a reserved keyword in parameter type annotations; the kwarg
   rule in the parser must allow it (and other soft keywords) in kwarg
   position so `poisson(rate = projected)` parses. Also ensure missing or
   positional args are rejected with real diagnostics, not a silent 0.0. *)
let test_poisson_rate_kwarg_parses () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta  : rate in [0.001, 5.0]
      gamma : rate in [0.01, 1.0]
    }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      in_bed {
        columns       { time : time, in_bed : count }
        projected = I
        emit_schedule = every 1 'days
        in_bed ~ poisson(rate = projected)
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 14 'days }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).likelihood with
  | Ir.Poisson { rate = { Ir.expr = Ir.Projected; _ } } -> ()
  | _ -> Alcotest.fail "expected Poisson{ rate = Projected }"

let test_poisson_positional_errors () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta  : rate in [0.001, 5.0]
      gamma : rate in [0.01, 1.0]
    }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      in_bed {
        columns       { time : time, in_bed : count }
        projected = I
        emit_schedule = every 1 'days
        in_bed ~ poisson(projected)
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 14 'days }
  |} in
  compile_expect_error_code ~code:"E250" ~contains:"poisson" src

let test_likelihood_unknown_kwarg_errors () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta  : rate in [0.001, 5.0]
      gamma : rate in [0.01, 1.0]
    }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      in_bed {
        columns       { time : time, in_bed : count }
        projected = I
        emit_schedule = every 1 'days
        in_bed ~ poisson(lambda = projected)
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 14 'days }
  |} in
  compile_expect_error_code ~code:"E251" ~contains:"lambda" src

(* ── Survey denominators (per-obs aux) ───────────────────────────────────── *)

(* A survey-positivity stream: `positive ~ binomial(n = tested, p = ...)`.
   `tested` is a declared aux value column referenced on the `~` RHS — it
   resolves to an `ObsColumnRef` leaf (not a parameter/compartment), and the
   model compiles. *)
let survey_positivity_model lik =
  Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    let N = S + I + R
    parameters {
      beta  : rate in [0.001, 5.0]
      gamma : rate in [0.01, 1.0]
    }
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    observations {
      survey {
        columns   { time : time, pos : count, tested : count }
        projected = I
        %s
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 14 'days }
  |} lik

let test_survey_denominator_resolves_to_obs_column_ref () =
  let src = survey_positivity_model
    "pos ~ binomial(n = tested, p = projected / N)" in
  let m = compile_expect_ok src in
  match (List.hd m.observations).likelihood with
  | Ir.Binomial { n = Ir.ObsColumnRef "tested"; _ } -> ()
  | Ir.Binomial { n; _ } ->
    Alcotest.failf "expected binomial n = ObsColumnRef \"tested\"; got %s"
      (Pp_expr.to_string n)
  | _ -> Alcotest.fail "expected a Binomial likelihood"

(* `test_compiler.ml` runs with dimcheck disabled
   globally (`Compiler.no_dim_check := true`, top of file), so the E304 checks
   on the binomial `n` and Poisson `rate` are exercised in `test_dimcheck.ml`
   (which runs dimcheck), not here. The parse/resolution surface (an aux column
   resolving to `ObsColumnRef`) is covered above. *)

(* A dead aux column — declared but never referenced on the `~` RHS — is the
   E277 dead-column error. *)
let test_unreferenced_aux_column_is_dead () =
  let src = survey_positivity_model
    "pos ~ binomial(n = 1000, p = projected / N)" in
  (* `tested` is declared but `n = 1000` (a constant), so `tested` is dead. *)
  compile_expect_error_code ~code:"E277" ~contains:"tested" src

(* ── Multi-source transitions ────────────────────────────────────────────── *)

(** Parser accepts `S + I --> I + I` on the source side. *)
let test_multi_source_parses () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { beta : rate in [0.0001, 1.0] }
    transitions {
      infect : S + I --> I + I  @ beta * S * I
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let _m = compile_expect_ok src in
  ()

(** Catalyst collapse: `S + I --> I + I` produces the same stoichiometry
    as the plain `S --> I` single-source form. The I on both sides
    should sum to zero and be dropped; the rate expression retains its
    reference to I. *)
let test_multi_source_catalyst_collapses () =
  let multi = {|
    time_unit = 'days
    compartments { S, I }
    parameters { beta : rate in [0.0001, 1.0] }
    transitions {
      infect : S + I --> I + I  @ beta * S * I
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let single = {|
    time_unit = 'days
    compartments { S, I }
    parameters { beta : rate in [0.0001, 1.0] }
    transitions {
      infect : S --> I  @ beta * S * I
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let m_multi  = compile_expect_ok multi  in
  let m_single = compile_expect_ok single in
  let stoich_of m =
    match m.Ir.transitions with
    | [t] -> List.sort compare t.Ir.stoichiometry
    | _   -> Alcotest.fail "expected exactly one transition"
  in
  let s_multi  = stoich_of m_multi  in
  let s_single = stoich_of m_single in
  Alcotest.(check (list (pair string int)))
    "catalyst-collapsed multi-source stoich == single-source stoich"
    s_single s_multi

(** Indexed multi-source: `bite[a in age] : X[a] + Iv --> I[a] + Iv`.
    Should expand to one transition per age value, each with Iv as a
    catalyst (collapsed to net zero) and X[a] → I[a] as the net flow.
    The stratified pattern is the canonical malaria use case. *)
let test_multi_source_indexed_by_age () =
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { X, I, Iv }
    stratify(by = age, only = [X, I])
    parameters {
      a_bite : rate in [0.01, 1.0]
      b_h    : probability
    }
    let N = X[child] + X[adult] + I[child] + I[adult]
    transitions {
      bite[a in age] : X[a] + Iv --> I[a] + Iv  @ a_bite * b_h * X[a] * Iv / N
    }
    init { X[child] = 100  X[adult] = 100  Iv = 10 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let m = compile_expect_ok src in
  (* Should expand to exactly two transitions (one per age value),
     each with net stoich {X[a]:-1, I[a]:+1} — Iv collapsed. *)
  let names = List.map (fun (t : Ir.transition) -> t.Ir.name) m.Ir.transitions in
  let sort_strs = List.sort compare in
  Alcotest.(check (list string))
    "one indexed transition per age value"
    ["bite_adult"; "bite_child"]
    (sort_strs names);
  List.iter (fun t ->
    let stoich = List.sort compare t.Ir.stoichiometry in
    let suffix =
      if t.Ir.name = "bite_child" then "child"
      else "adult"
    in
    let expected = List.sort compare [
      (Printf.sprintf "X_%s" suffix, -1);
      (Printf.sprintf "I_%s" suffix,  1);
    ] in
    Alcotest.(check (list (pair string int)))
      (Printf.sprintf "%s stoich has catalyst Iv collapsed" t.Ir.name)
      expected stoich
  ) m.Ir.transitions

(** True bimolecular (non-catalyst) source: `A + B --> C`. Stoichiometry
    must be {A: -1, B: -1, C: +1}. *)
let test_multi_source_bimolecular_stoich () =
  let src = {|
    time_unit = 'days
    compartments { A, B, C }
    parameters { k : rate in [0.0001, 1.0] }
    transitions {
      react : A + B --> C  @ k * A * B
    }
    init { A = 100  B = 100  C = 0 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m = compile_expect_ok src in
  let t = match m.Ir.transitions with
    | [t] -> t
    | _   -> Alcotest.fail "expected exactly one transition"
  in
  let got = List.sort compare t.Ir.stoichiometry in
  let expected = List.sort compare [("A", -1); ("B", -1); ("C", 1)] in
  Alcotest.(check (list (pair string int)))
    "A + B --> C produces {A:-1, B:-1, C:+1}"
    expected got

(* ── unchecked_dim per-expression dimensional escape ────────────────────── *)

(** Happy path: `unchecked_dim(expr, dim = population, reason = "…")`
    compiles and produces an Ir.UncheckedDim with the asserted dim. *)
let test_unchecked_dim_parses () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  alpha : real dim 1  iota : real dim P }
    transitions {
      infection : S --> I
        @ beta * unchecked_dim((I + iota)^alpha,
                               dim = population,
                               reason = "He et al. 2010 α-mixing exponent")
                * S / (S + I + R)
      recovery : I --> R @ beta * I
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m = compile_expect_ok src in
  (* The first transition's rate should contain an UncheckedDim node
     somewhere in its AST. *)
  let rec contains_unchecked = function
    | Ir.UncheckedDim u ->
      Alcotest.(check (pair int int)) "asserted dim is population (1,0)"
        (1, 0) (u.Ir.dim_p, u.Ir.dim_t);
      Alcotest.(check bool) "reason preserved" true
        (u.Ir.reason = "He et al. 2010 α-mixing exponent");
      true
    | Ir.BinOp b -> contains_unchecked b.left || contains_unchecked b.right
    | Ir.UnOp u  -> contains_unchecked u.arg
    | Ir.Cond c  -> contains_unchecked c.pred || contains_unchecked c.then_ || contains_unchecked c.else_
    | _ -> false
  in
  let tr = List.hd m.Ir.transitions in
  Alcotest.(check bool) "transition rate contains UncheckedDim" true
    (contains_unchecked tr.Ir.rate)

(** Missing `reason` kwarg → E240. *)
let test_unchecked_dim_requires_reason () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { beta : rate  alpha : real dim 1  iota : real dim P }
    transitions {
      infect : S --> I
        @ beta * unchecked_dim((I + iota)^alpha, dim = population) * S / (S + I)
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  compile_expect_error_code ~code:"E240" ~contains:"reason" src

(** Unknown dim name → E240 with domain-name hint. *)
let test_unchecked_dim_unknown_dim_name () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { beta : rate  alpha : real dim 1  iota : real dim P }
    transitions {
      infect : S --> I
        @ beta * unchecked_dim((I + iota)^alpha,
                               dim = bananas,
                               reason = "test")
                * S / (S + I)
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  compile_expect_error_code ~code:"E240" ~contains:"bananas" src

(** The He-style model compiles — a dimensionally-inhomogeneous rate
    expression typechecks when wrapped in `unchecked_dim`. *)
let test_unchecked_dim_he_style_typechecks () =
  let src = {|
    time_unit = 'days
    compartments { S, E, I, R }
    parameters {
      beta  : rate
      alpha : real dim 1
      iota  : real dim P
      sigma : rate
      gamma : rate
    }
    let N = S + E + I + R
    transitions {
      infect   : S --> E @ beta * unchecked_dim((I + iota)^alpha,
                                                 dim = population,
                                                 reason = "He 2010 mixing")
                              * S / N
      progress : E --> I @ sigma * E
      recover  : I --> R @ gamma * I
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let _m = compile_expect_ok src in
  ()

(* ── Unit annotations on forcing (gh#8) ─────────────────────────────────── *)

(** Required tier-3 unit literal on sinusoidal forcing; IR dim
    populated from it. *)
let test_sinusoidal_per_day_dim () =
  let src = {|
    time_unit = 'days
    compartments { S }
    parameters { amp : rate  baseline : rate }
    forcing {
      seasonal : sinusoidal 'per_day {
        amplitude = amp
        period    = 365.25 'days
        phase     = 0.0
        baseline  = baseline
      }
    }
    transitions { infect : S --> @ seasonal * S }
    init { S = 1000 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m = compile_expect_ok src in
  match m.Ir.time_functions with
  | [tf] ->
    let (p, t) = tf.Ir.dim in
    Alcotest.(check (pair int int)) "'per_day → (0,-1)" (0, -1) (p, t)
  | _ -> Alcotest.fail "expected one time_function"

(** The `'ratio` literal for dimensionless multipliers. *)
let test_sinusoidal_ratio_dim () =
  let src = {|
    time_unit = 'days
    compartments { S }
    parameters { beta : rate }
    forcing {
      seasonal : sinusoidal 'ratio {
        amplitude = 0.3
        period    = 365.25 'days
        phase     = 0.0
        baseline  = 1.0
      }
    }
    transitions { infect : S --> @ beta * seasonal * S }
    init { S = 1000 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m = compile_expect_ok src in
  match m.Ir.time_functions with
  | [tf] -> Alcotest.(check (pair int int)) "'ratio → (0,0)" (0, 0) tf.Ir.dim
  | _ -> Alcotest.fail "expected one time_function"

(** `'count` unit literal — for population-count forcings. *)
let test_sinusoidal_count_dim () =
  let src = {|
    time_unit = 'days
    compartments { S }
    parameters { p : count  q : rate }
    forcing {
      popsize : sinusoidal 'count {
        amplitude = 0.0
        period    = 365 'days
        phase     = 0.0
        baseline  = p
      }
    }
    transitions { out : S --> @ q * S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  let m = compile_expect_ok src in
  match m.Ir.time_functions with
  | [tf] -> Alcotest.(check (pair int int)) "'count → (1,0)" (1, 0) tf.Ir.dim
  | _ -> Alcotest.fail "expected one time_function"

(* ── gh#308 — file-backed interpolated forcing with an ISO-date time_col ──────
   A `data = "..."` interpolated forcing whose time_col holds ISO dates must
   auto-convert them to internal time via the model's origin + time_unit, the
   same rule observation-data time columns and instant/duration tables follow.
   Pre-fix the loader parsed the time cell with `float_of_string_opt` only, so a
   date cell silently dropped the row's time while keeping its value — leaving
   an empty times array against a full values array, which the runtime
   interpolated to 0.0 everywhere (silent-wrong). *)
let extract_interpolated_times (m : Ir.model) name =
  let tf = List.find (fun (t : Ir.time_function) -> t.Ir.name = name) m.Ir.time_functions in
  match tf.Ir.kind with
  | Ir.Interpolated { source = Ir.Knots i; _ } ->
    List.map (function
      | Ir.Const f -> f
      | _ -> Alcotest.fail "interpolated time knot is not a constant")
      i.times
  | _ -> Alcotest.failf "forcing %s is not interpolated" name

let test_interpolated_iso_date_time_col () =
  let tmp = Filename.temp_file "camdl_forcing_iso" ".tsv" in
  let oc = open_out tmp in
  output_string oc "time\tvalue\n";
  output_string oc "2016-01-31\t100\n";
  output_string oc "2016-12-31\t200\n";
  output_string oc "2017-12-31\t300\n";
  close_out oc;
  let src = Printf.sprintf {|
    time_unit = 'days
    origin    = date("2016-01-01")
    compartments { S }
    parameters { dummy : rate }
    forcing {
      eff : interpolated 'count { data = "%s"  time_col = "time"  value_col = "value"  method = linear }
    }
    transitions { drain : S --> @ dummy * eff * S }
    init { S = 100 }
    simulate { from = date("2016-01-01")  to = date("2018-01-01") }
  |} tmp in
  let m = compile_expect_ok src in
  Sys.remove tmp;
  (* 2016-01-01 origin: Jan 31 → 30, Dec 31 → 365 (2016 leap), 2017-12-31 → 730. *)
  Alcotest.(check (list (float 1e-6))) "ISO dates resolve to day-offsets"
    [30.; 365.; 730.] (extract_interpolated_times m "eff")

(** A numeric time_col is unchanged — day-offsets pass straight through. *)
let test_interpolated_numeric_time_col () =
  let tmp = Filename.temp_file "camdl_forcing_num" ".tsv" in
  let oc = open_out tmp in
  output_string oc "day\tvalue\n";
  output_string oc "30\t100\n";
  output_string oc "365\t200\n";
  output_string oc "730\t300\n";
  close_out oc;
  let src = Printf.sprintf {|
    time_unit = 'days
    origin    = date("2016-01-01")
    compartments { S }
    parameters { dummy : rate }
    forcing {
      eff : interpolated 'count { data = "%s"  time_col = "day"  value_col = "value"  method = linear }
    }
    transitions { drain : S --> @ dummy * eff * S }
    init { S = 100 }
    simulate { from = date("2016-01-01")  to = date("2018-01-01") }
  |} tmp in
  let m = compile_expect_ok src in
  Sys.remove tmp;
  Alcotest.(check (list (float 1e-6))) "numeric day-offsets pass through"
    [30.; 365.; 730.] (extract_interpolated_times m "eff")

(** An ISO-date time_col with no model origin is a hard error (E209), not a
    silent fall-through to 0. *)
let test_interpolated_iso_date_no_origin_errors () =
  let tmp = Filename.temp_file "camdl_forcing_iso_noorigin" ".tsv" in
  let oc = open_out tmp in
  output_string oc "time\tvalue\n";
  output_string oc "2016-01-31\t100\n";
  output_string oc "2016-12-31\t200\n";
  close_out oc;
  let src = Printf.sprintf {|
    time_unit = 'days
    compartments { S }
    parameters { dummy : rate }
    forcing {
      eff : interpolated 'count { data = "%s"  time_col = "time"  value_col = "value"  method = linear }
    }
    transitions { drain : S --> @ dummy * eff * S }
    init { S = 100 }
    simulate { from = 0 'days  to = 10 'days }
  |} tmp in
  compile_expect_error_code ~code:"E209" ~contains:"origin" src;
  Sys.remove tmp

(** Forcing decl without a unit literal fails at parse time. *)
let test_forcing_without_unit_errors () =
  (* gh#8: every forcing declaration must carry a tier-3 unit
     literal. Omitting it silently produced a dimensionless-by-default
     forcing, and the dim-checker later disagreed with downstream rate
     expressions. The parser rejects the shape (E001 syntax error). *)
  let src = {|
    time_unit = 'days
    compartments { S }
    parameters { baseline : rate }
    forcing {
      seasonal : sinusoidal {
        amplitude = 0.3
        period    = 365.25 'days
        phase     = 0.0
        baseline  = baseline
      }
    }
    transitions { out : S --> @ baseline * seasonal * S }
    init { S = 1 }
    simulate { from = 0 'days  to = 1 'days }
  |} in
  compile_expect_error_code ~code:"E001" ~contains:"" src

(** Comma-separated entries in a scenario `set`/`scale` block are rejected
    with a separator hint. Entries are newline-separated; commas are reserved
    for `[...]` lists and `(...)` argument lists. Pre-fix this surfaced as a
    bare E001 pointing at the second key with no explanation; post-fix the
    E001 message names the separator ("newlines, not commas") and shows the
    corrected multi-line form. ("Error messages are a feature.") *)
let test_scenario_set_comma_separator_hint () =
  let src = {|
    time_unit = 'days
    compartments { S }
    parameters {
      mu : rate in [0.001, 10.0]
      nu : rate in [0.001, 10.0]
    }
    init { S = 1000 }
    transitions { death : S --> @ mu * S }
    simulate { from = 0 'days  to = 20 'days }
    scenarios {
      baseline { set = { mu = 0.1, nu = 0.2 } }
    }
  |} in
  compile_expect_error_code ~code:"E001" ~contains:"newlines, not commas" src

(* ── DerivedExpr projection (gh#7) ──────────────────────────────────────── *)

(** Bare arithmetic in `projected = ...` — the general form for pooled
    prevalence, fractions, and any state-dependent scalar observable.
    Proves the DSL supports `x + y` without needing a `prevalence(x, y)`
    shortcut. Emits `Ir::DerivedExpr`. *)
let test_projected_bare_sum_emits_derived_expr () =
  let src = {|
    time_unit = 'days
    compartments { S, I_m, I_s, R }
    parameters { beta : rate  gamma : rate  rho : rate }
    transitions {
      infect    : S --> I_m   @ beta * S * (I_m + I_s) / (S + I_m + I_s + R)
      worsen    : I_m --> I_s @ rho * I_m
      recover_m : I_m --> R   @ gamma * I_m
      recover_s : I_s --> R   @ gamma * I_s
    }
    observations {
      prev {
        columns       { time : time, prev : count }
        projected = I_m + I_s
        emit_schedule = every 1 'weeks
        prev ~ poisson(rate = projected)
      }
    }
    init { S = 999  I_m = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let m = compile_expect_ok src in
  let obs = List.hd m.Ir.observations in
  match obs.Ir.projection with
  | Ir.DerivedExpr _ -> ()  (* shape is right; CLI path evaluates it *)
  | other ->
    Alcotest.failf "expected DerivedExpr, got %s"
      (match other with
       | Ir.CurrentPop _ -> "CurrentPop"
       | Ir.CurrentPopSum _ -> "CurrentPopSum"
       | Ir.CumulativeFlow _ -> "CumulativeFlow"
       | Ir.CumulativeFlowSum _ -> "CumulativeFlowSum"
       | Ir.FlowRatio _ -> "FlowRatio"
       | Ir.FlowBindings _ -> "FlowBindings"
       | Ir.DerivedExpr _ -> "DerivedExpr")

(** Prevalence-as-proportion — the canonical Garki/surveillance form.
    `projected = (I_m + I_s) / (S + I_m + I_s + R)` compiles. *)
let test_projected_proportion_compiles () =
  let src = {|
    time_unit = 'days
    compartments { S, I_m, I_s, R }
    parameters { beta : rate  gamma : rate  rho : rate  N_tested : count
                 rho_sens : probability  rho_spec : probability }
    transitions {
      infect    : S --> I_m   @ beta * S * (I_m + I_s) / (S + I_m + I_s + R)
      worsen    : I_m --> I_s @ rho * I_m
      recover_m : I_m --> R   @ gamma * I_m
      recover_s : I_s --> R   @ gamma * I_s
    }
    observations {
      slide {
        columns       { time : time, slide : count }
        projected = (I_m + I_s) / (S + I_m + I_s + R)
        emit_schedule = every 1 'weeks
        slide ~ diagnostic_test(
          base = binomial(n = N_tested, p = projected),
          sens = rho_sens, spec = rho_spec
        )
      }
    }
    init { S = 999  I_m = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let _m = compile_expect_ok src in
  ()

(* ── Hierarchical priors: cycle + self-reference detection ─────────────────── *)

(** Self-reference: `alpha ~ normal(mu = alpha, ...)` must be
    rejected at compile time. *)
let test_hierarchical_self_reference_rejected () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters {
      alpha : rate ~ log_normal(mu = alpha, sigma = 0.5)
    }
    transitions { infect : S --> I @ alpha * S }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E236" ~contains:"alpha" src

(** Two-parameter cycle: `a ~ f(b); b ~ f(a)` — rejected. *)
let test_hierarchical_cycle_rejected () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters {
      alpha : rate ~ log_normal(mu = beta,  sigma = 0.5)
      beta  : rate ~ log_normal(mu = alpha, sigma = 0.5)
    }
    transitions { infect : S --> I @ alpha * S }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E236" ~contains:"cycle" src

(** Deep chain (3 levels): `c ~ f(b); b ~ f(a); a ~ Normal(...)`
    must compile cleanly — it's a legitimate hierarchy, not a cycle. *)
let test_hierarchical_three_level_chain_compiles () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters {
      grand_mu  : rate     ~ half_normal(sigma = 1.0)
      mu_alpha  : rate     ~ log_normal(mu = grand_mu, sigma = 0.5)
      alpha     : rate     ~ log_normal(mu = mu_alpha, sigma = 0.3)
    }
    transitions { infect : S --> I @ alpha * S }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let _m = compile_expect_ok src in
  ()

(* ── Hierarchical priors: parse + IR ────────────────────────────────────── *)

(** Parser accepts `| <dim>` pooling clause on an indexed param's prior. *)
let test_hierarchical_prior_parses () =
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, I }
    stratify(by = age, only = [S, I])
    parameters {
      mu_alpha    : rate     ~ half_normal(sigma = 0.1)
      sigma_alpha : positive ~ half_normal(sigma = 0.05)
      alpha[age]  : rate     ~ log_normal(mu = mu_alpha, sigma = sigma_alpha) | age
      beta        : rate     in [0.001, 5.0]
    }
    transitions {
      infect[a in age]  : S[a] --> I[a]  @ beta * S[a] * (I[child] + I[adult])
      recover[a in age] : I[a] --> S[a]  @ alpha[a] * I[a]
    }
    init { S[child] = 500  S[adult] = 500  I[child] = 5 }
    simulate { from = 0 'days  to = 60 'days }
  |} in
  let _m = compile_expect_ok src in
  ()

(** Hierarchical plain-scalar plumbing: a scalar leaf (no `| dim`) whose
    prior references another parameter is also hierarchical. Used when the
    hyperparent structure is flat (no pooling across dimensions).

    Shape of the IR after expansion:
    - mu_beta, sigma_beta: `(Ir.param_prior_dist parameter) = Some (Normal_p / HalfNormal ...)`,
      `(Ir.param_hierarchical parameter) = None`
    - beta: `(Ir.param_prior_dist parameter) = None`, `(Ir.param_hierarchical parameter) = Some {...}`
    The `hierarchical` field stores the kwarg expressions so inference can
    resolve them against current hyperparam values at evaluation time. *)
let test_hierarchical_scalar_leaf_ir_shape () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      mu_beta    : rate     ~ half_normal(sigma = 1.0)
      sigma_beta : positive ~ half_normal(sigma = 0.5)
      beta       : rate     ~ log_normal(mu = mu_beta, sigma = sigma_beta)
      gamma      : rate     in [0.01, 1.0]
    }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let m = compile_expect_ok src in
  let find_param n =
    List.find_opt (fun (p : Ir.parameter) -> p.Ir.name = n) m.Ir.parameters
  in
  let mu_p = Option.get (find_param "mu_beta") in
  let sig_p = Option.get (find_param "sigma_beta") in
  let beta_p = Option.get (find_param "beta") in
  (* Hyperparents carry plain priors. *)
  Alcotest.(check bool) "mu_beta has plain prior"
    true ((Ir.param_prior_dist mu_p) <> None && (Ir.param_hierarchical mu_p) = None);
  Alcotest.(check bool) "sigma_beta has plain prior"
    true ((Ir.param_prior_dist sig_p) <> None && (Ir.param_hierarchical sig_p) = None);
  (* beta is a leaf: hierarchical, no float prior. *)
  Alcotest.(check bool) "beta has hierarchical prior"
    true ((Ir.param_prior_dist beta_p) = None && (Ir.param_hierarchical beta_p) <> None);
  match (Ir.param_hierarchical beta_p) with
  | Some h ->
    Alcotest.(check string) "leaf dist kind" "log_normal" (Ir.hierarchical_kind_name h.Ir.hkind);
    (* `mu` arg references parameter mu_beta *)
    let mu_arg = List.assoc "mu" h.Ir.hargs in
    Alcotest.(check bool) "mu arg references mu_beta"
      true (mu_arg = Ir.Param "mu_beta");
    let sig_arg = List.assoc "sigma" h.Ir.hargs in
    Alcotest.(check bool) "sigma arg references sigma_beta"
      true (sig_arg = Ir.Param "sigma_beta")
  | None -> Alcotest.fail "expected Some hierarchical"

(** Indexed hierarchical param: `alpha[age]` with `| age` pool clause
    should produce one IR parameter per age value, each with the same
    hierarchical structure pointing at the shared hyperparameters. *)
let test_hierarchical_indexed_ir_shape () =
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, I }
    stratify(by = age, only = [S, I])
    parameters {
      mu_alpha    : rate     ~ half_normal(sigma = 0.1)
      sigma_alpha : positive ~ half_normal(sigma = 0.05)
      alpha[age]  : rate     ~ log_normal(mu = mu_alpha, sigma = sigma_alpha) | age
      beta        : rate     in [0.001, 5.0]
    }
    transitions {
      infect[a in age]  : S[a] --> I[a]  @ beta * S[a] * (I[child] + I[adult])
      recover[a in age] : I[a] --> S[a]  @ alpha[a] * I[a]
    }
    init { S[child] = 500  S[adult] = 500  I[child] = 5 }
    simulate { from = 0 'days  to = 60 'days }
  |} in
  let m = compile_expect_ok src in
  let names = List.map (fun (p : Ir.parameter) -> p.Ir.name) m.Ir.parameters
              |> List.sort compare in
  (* alpha should be expanded into alpha_child and alpha_adult. *)
  Alcotest.(check bool) "alpha_child is a parameter"
    true (List.mem "alpha_child" names);
  Alcotest.(check bool) "alpha_adult is a parameter"
    true (List.mem "alpha_adult" names);
  (* Both should have hierarchical priors pointing at mu_alpha / sigma_alpha. *)
  List.iter (fun n ->
    let p = List.find (fun (p : Ir.parameter) -> p.Ir.name = n) m.Ir.parameters in
    match (Ir.param_hierarchical p) with
    | Some h ->
      Alcotest.(check string) (n ^ " dist kind") "log_normal" (Ir.hierarchical_kind_name h.Ir.hkind);
      Alcotest.(check string) (n ^ " pool_over") "age" h.Ir.hpool_over;
      let mu_arg = List.assoc "mu" h.Ir.hargs in
      Alcotest.(check bool) (n ^ " mu refs mu_alpha") true (mu_arg = Ir.Param "mu_alpha");
    | None -> Alcotest.failf "%s missing hierarchical prior" n
  ) ["alpha_child"; "alpha_adult"]

(* ── Probabilistic branching on destination ─────────────────────────────── *)

(** Parser accepts `X --> {Y : p, Z : 1-p} @ rate`. *)
let test_branching_parses () =
  let src = {|
    time_unit = 'days
    compartments { S, Y, Z }
    parameters {
      beta   : rate        in [0.001, 5.0]
      p_symp : probability in [0.01, 0.99]
    }
    transitions {
      infection : S --> { Y : p_symp, Z : 1 - p_symp }  @ beta * S
    }
    init { S = 1000 }
    simulate { from = 0 'days  to = 50 'days }
  |} in
  let m = compile_expect_ok src in
  (* Should expand to exactly two transitions. *)
  Alcotest.(check int)
    "branching desugars to one transition per branch"
    2 (List.length m.Ir.transitions)

(** Equivalence: the branching sugar produces the same IR as two
    hand-written transitions with the weight-scaled rates. *)
let test_branching_equivalent_to_two_transitions () =
  let sugar_src = {|
    time_unit = 'days
    compartments { S, Y, Z }
    parameters {
      beta   : rate        in [0.001, 5.0]
      p_symp : probability in [0.01, 0.99]
    }
    transitions {
      infection : S --> { Y : p_symp, Z : 1 - p_symp }  @ beta * S
    }
    init { S = 1000 }
    simulate { from = 0 'days  to = 50 'days }
  |} in
  let manual_src = {|
    time_unit = 'days
    compartments { S, Y, Z }
    parameters {
      beta   : rate        in [0.001, 5.0]
      p_symp : probability in [0.01, 0.99]
    }
    transitions {
      to_Y : S --> Y  @ p_symp * (beta * S)
      to_Z : S --> Z  @ (1 - p_symp) * (beta * S)
    }
    init { S = 1000 }
    simulate { from = 0 'days  to = 50 'days }
  |} in
  let ms = compile_expect_ok sugar_src in
  let mm = compile_expect_ok manual_src in
  (* Match transitions by destination compartment (the one with delta = +1). *)
  let stoich_of (t : Ir.transition) = List.sort compare t.Ir.stoichiometry in
  let dest_of (t : Ir.transition) =
    match List.find_opt (fun (_, d) -> d > 0) t.Ir.stoichiometry with
    | Some (n, _) -> n
    | None -> Alcotest.failf "transition %s has no destination" t.Ir.name
  in
  let by_dest lst =
    List.map (fun t -> (dest_of t, t)) lst
    |> List.sort (fun (a, _) (b, _) -> compare a b)
  in
  let sugar_by_dst  = by_dest ms.Ir.transitions in
  let manual_by_dst = by_dest mm.Ir.transitions in
  Alcotest.(check (list string))
    "same set of destinations"
    (List.map fst manual_by_dst)
    (List.map fst sugar_by_dst);
  List.iter2 (fun (d_s, (s : Ir.transition)) (d_m, (m : Ir.transition)) ->
    assert (d_s = d_m);
    Alcotest.(check bool)
      (Printf.sprintf "stoich for dest %s matches" d_s)
      true
      (stoich_of s = stoich_of m);
    Alcotest.(check bool)
      (Printf.sprintf "rate for dest %s matches" d_s)
      true
      (s.Ir.rate = m.Ir.rate)
  ) sugar_by_dst manual_by_dst

(** Indexed branching: `bite[a in age] : X[a] --> {Y_s[a] : p[a], Y_a[a] : 1-p[a]}`.
    Should produce |age| × 2 = 4 transitions for age = [child, adult]. *)
let test_branching_indexed_by_age () =
  let src = {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { X, Y_s, Y_a }
    stratify(by = age)
    parameters {
      h_eff  : rate
      p_symp_child : probability
      p_symp_adult : probability
    }
    transitions {
      bite[a in age] : X[a] --> { Y_s[a] : p_symp_child, Y_a[a] : 1 - p_symp_child }
        @ h_eff * X[a]
    }
    init { X[child] = 500  X[adult] = 500 }
    simulate { from = 0 'days  to = 30 'days }
  |} in
  let m = compile_expect_ok src in
  (* 2 age values × 2 branches = 4 generated transitions. *)
  Alcotest.(check int)
    "indexed branching expands to |age|*|branches| transitions"
    4 (List.length m.Ir.transitions)

(* ── Destination-split weights must sum to 1 (gh#1205) ─────────────────── *)

(* A destination split whose weights are written [w] in the transition
   `recovery : I --> { R : w_R, Q : w_Q } @ gamma * I` (line 12 of the source),
   with an optional extra declaration block. *)
let branch_weight_src ?(extra = "") weights = Printf.sprintf {|time_unit = 'days
compartments { S, I, R, Q }
let N = S + I + R + Q
parameters {
  beta  : rate        in [0.001, 2.0]
  gamma : rate        in [0.001, 1.0]
  p     : probability in [0.01, 0.99]
}
%s
transitions {
  infection : S --> I  @ beta * S * (I / N)
  recovery  : I --> { %s } @ gamma * I
}
init {
  S = 990
  I = 10
}
simulate { from = 0 'days
  to = 50 'days }
|} extra weights

(** The reproduction from gh#1205: constant weights summing to 1.2 drain I
    at 1.2·γI. Rejected, located on the transition, naming the sum. *)
let test_branch_weights_over_one_rejected () =
  let src = branch_weight_src "R : 0.5, Q : 0.7" in
  compile_expect_error_code ~code:"E423" ~contains:"1.2" src;
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile ~name:"test_err" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Ok _ -> Alcotest.fail "expected E423"
  | Error e ->
    Alcotest.(check (option int)) "E423 is located on the transition"
      (Some 12) (line_of_code ~code:"E423" e)

(** A sum below 1 lowers the outflow just as a sum above raises it. *)
let test_branch_weights_under_one_rejected () =
  compile_expect_error_code ~code:"E423" ~contains:"0.9"
    (branch_weight_src "R : 0.6, Q : 0.3")

(** A `let`-bound constant is a compile-time constant too. *)
let test_branch_weights_let_constant_rejected () =
  compile_expect_error_code ~code:"E423" ~contains:"recovery"
    (branch_weight_src ~extra:"let w = 0.7" "R : 0.5, Q : w")

(** Constant weights summing to 1, including through arithmetic and a let. *)
let test_branch_weights_sum_to_one_ok () =
  List.iter (fun w -> ignore (compile_expect_ok (branch_weight_src w)))
    [ "R : 0.9, Q : 0.1"; "R : 1 / 4, Q : 3 / 4"; "R : 0.25, Q : 1 - 0.25" ];
  ignore (compile_expect_ok
    (branch_weight_src ~extra:"let w = 0.3" "R : w, Q : 1 - w"))

(** Within the tolerance (1e-9): sums that are 1 on paper but not in
    floating point (0.7 + 0.2 + 0.1 is 0.9999999999999999; 1/3 three times),
    and ten-digit decimals. *)
let test_branch_weights_within_tolerance_ok () =
  let three = {|time_unit = 'days
compartments { I, A, B, C }
parameters { gamma : rate in [0.001, 1.0] }
transitions {
  split : I --> { A : 1 / 3, B : 1 / 3, C : 1 / 3 } @ gamma * I
  again : A --> { B : 0.7, C : 0.2, I : 0.1 } @ gamma * A
  close : B --> { A : 0.3333333333, C : 0.6666666667 } @ gamma * B
}
init { I = 10 }
simulate { from = 0 'days
  to = 5 'days }
|} in
  ignore (compile_expect_ok three)

(** Just outside the tolerance is rejected: 0.5 + 0.500001. *)
let test_branch_weights_outside_tolerance_rejected () =
  compile_expect_error_code ~code:"E423" ~contains:"recovery"
    (branch_weight_src "R : 0.5, Q : 0.500001")

(** Every compile-time-constant spelling is checked, not only bare numbers:
    a unit literal, a constant function, `min`/`max`, a let of such. *)
let test_branch_weights_other_constant_spellings_rejected () =
  List.iter (fun (extra, w) ->
    compile_expect_error_code ~code:"E423" ~contains:"recovery"
      (branch_weight_src ~extra w))
    [ ("", "R : 0.5 'ratio, Q : 0.7 'ratio");
      ("", "R : exp(0), Q : min(0.5, 0.9)");
      ("let w = max(0.2, 0.7)", "R : 0.5, Q : w") ]

let test_branch_weights_other_constant_spellings_ok () =
  List.iter (fun w -> ignore (compile_expect_ok (branch_weight_src w)))
    [ "R : 0.5 'ratio, Q : 0.5 'ratio"; "R : exp(0) - 0.5, Q : max(0.2, 0.5)" ]

(** A constant weight outside [0, 1] is refused even when the weights sum
    to 1: `{ R : 1.5, Q : -0.5 }` gave Q a negative rate. *)
let test_branch_weights_out_of_range_rejected () =
  compile_expect_error_code ~code:"E423" ~contains:"outside [0, 1]"
    (branch_weight_src "R : 1.5, Q : -0.5")

(** The range check applies to each constant weight, also beside a
    parameter weight (whose sum cannot be checked). *)
let test_branch_weights_out_of_range_beside_param_rejected () =
  compile_expect_error_code ~code:"E423" ~contains:"outside [0, 1]"
    (branch_weight_src "R : p, Q : 1.5")

(** A non-finite constant weight is refused: `0 / 0` is NaN, and a NaN sum
    compares false with any tolerance. *)
let test_branch_weights_non_finite_rejected () =
  compile_expect_error_code ~code:"E423" ~contains:"not a finite number"
    (branch_weight_src "R : 0 / 0, Q : 1");
  compile_expect_error_code ~code:"E423" ~contains:"not a finite number"
    (branch_weight_src "R : p, Q : 1 / 0")

(** The boundary values 0 and 1 are probabilities. *)
let test_branch_weights_boundary_ok () =
  ignore (compile_expect_ok (branch_weight_src "R : 1, Q : 0"))

(** Parameterised weights cannot be checked at compile time and are
    accepted; the outflow is the rate times their sum. *)
let test_branch_weights_parameterised_ok () =
  List.iter (fun w -> ignore (compile_expect_ok (branch_weight_src w)))
    [ "R : p, Q : 1 - p"; "R : p, Q : 0.5" ]

(* ── diagnostic_test likelihood sugar ────────────────────────────────────── *)

(** Minimal model exercising `diagnostic_test(base = binomial, sens, spec)`. *)
let test_diagnostic_test_parses () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta     : rate        in [0.001, 5.0]
      gamma    : rate        in [0.01, 1.0]
      rho_sens : probability in [0.5, 1.0]
      rho_spec : probability in [0.5, 1.0]
      N_tested : count       in [10, 10000]
    }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      slide_positivity {
        columns       { time : time, slide_positivity : count }
        projected = I
        emit_schedule = every 1 'weeks
        slide_positivity ~ diagnostic_test(
          base = binomial(n = N_tested, p = projected),
          sens = rho_sens,
          spec = rho_spec
        )
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 14 'days }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).likelihood with
  | Ir.Binomial _ -> ()  (* sugar desugared to Binomial ✓ *)
  | _ -> Alcotest.fail "expected Binomial after diagnostic_test desugar"

(** The sugar must produce IR byte-identical to the hand-inlined
    `binomial(n, p = sens * projected + (1 - spec) * (1 - projected))`
    form. *)
let test_diagnostic_test_equivalence () =
  let sugar_src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta     : rate        in [0.001, 5.0]
      gamma    : rate        in [0.01, 1.0]
      rho_sens : probability in [0.5, 1.0]
      rho_spec : probability in [0.5, 1.0]
      N_tested : count       in [10, 10000]
    }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      slide_positivity {
        columns       { time : time, slide_positivity : count }
        projected = I
        emit_schedule = every 1 'weeks
        slide_positivity ~ diagnostic_test(
          base = binomial(n = N_tested, p = projected),
          sens = rho_sens,
          spec = rho_spec
        )
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 14 'days }
  |} in
  let manual_src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta     : rate        in [0.001, 5.0]
      gamma    : rate        in [0.01, 1.0]
      rho_sens : probability in [0.5, 1.0]
      rho_spec : probability in [0.5, 1.0]
      N_tested : count       in [10, 10000]
    }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      slide_positivity {
        columns       { time : time, slide_positivity : count }
        projected = I
        emit_schedule = every 1 'weeks
        slide_positivity ~ binomial(
          n = N_tested,
          p = rho_sens * projected + (1 - rho_spec) * (1 - projected)
        )
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 14 'days }
  |} in
  let m_sugar  = compile_expect_ok sugar_src  in
  let m_manual = compile_expect_ok manual_src in
  match (List.hd m_sugar.observations).likelihood,
        (List.hd m_manual.observations).likelihood with
  | Ir.Binomial s, Ir.Binomial m ->
    Alcotest.(check bool) "n expressions equal" true (s.n = m.n);
    Alcotest.(check bool) "p expressions equal" true (s.p = m.p)
  | _ -> Alcotest.fail "both models should have Binomial likelihood"

(** Bernoulli base (one test per individual). *)
let test_diagnostic_test_bernoulli () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta     : rate        in [0.001, 5.0]
      gamma    : rate        in [0.01, 1.0]
      rho_sens : probability in [0.5, 1.0]
      rho_spec : probability in [0.5, 1.0]
    }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      any_positive {
        columns       { time : time, any_positive : count }
        projected = I
        emit_schedule = every 1 'days
        any_positive ~ diagnostic_test(
          base = bernoulli(p = projected),
          sens = rho_sens,
          spec = rho_spec
        )
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 14 'days }
  |} in
  let m = compile_expect_ok src in
  match (List.hd m.observations).likelihood with
  | Ir.Bernoulli _ -> ()
  | _ -> Alcotest.fail "expected Bernoulli after diagnostic_test desugar"

let test_diagnostic_test_bad_base () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  rho_sens : probability  rho_spec : probability }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      cases {
        columns       { time : time, cases : count }
        projected = I
        emit_schedule = every 1 'weeks
        cases ~ diagnostic_test(
          base = poisson(rate = projected),
          sens = rho_sens,
          spec = rho_spec
        )
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 14 'days }
  |} in
  compile_expect_error_code ~code:"E253" ~contains:"poisson" src

let test_diagnostic_test_missing_kwargs () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  rho_sens : probability  N_tested : count }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      cases {
        columns       { time : time, cases : count }
        projected = I
        emit_schedule = every 1 'weeks
        cases ~ diagnostic_test(
          base = binomial(n = N_tested, p = projected),
          sens = rho_sens
        )
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 14 'days }
  |} in
  compile_expect_error_code ~code:"E254" ~contains:"diagnostic_test" src

(* gh#1323: a `diagnostic_test` whose `sens` and `spec` are [sens] and [spec],
   with `rho_sens`, `rho_spec` (declared `probability`) and the unindexed let
   `lab = 0.9` in scope. *)
let diagnostic_test_accuracy_src ~sens ~spec = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta     : rate        in [0.001, 5.0]
      gamma    : rate        in [0.01, 1.0]
      rho_sens : probability in [0.5, 1.0]
      rho_spec : probability in [0.5, 1.0]
      N_tested : count       in [10, 10000]
    }
    let lab = 0.9
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      slide_positivity {
        columns       { time : time, slide_positivity : count }
        projected = I / (S + I + R)
        emit_schedule = every 1 'weeks
        slide_positivity ~ diagnostic_test(
          base = binomial(n = N_tested, p = projected),
          sens = %s,
          spec = %s
        )
      }
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 14 'days }
  |} sens spec

(** A constant `sens` or `spec` outside [0, 1] is E379, whichever way the
    constant is spelled: a literal, a negative literal, arithmetic, or an
    unindexed let. The message names the argument and its value. *)
let test_diagnostic_test_accuracy_out_of_range_rejected () =
  List.iter (fun (sens, spec, contains) ->
      compile_expect_error_code ~code:"E379" ~contains
        (diagnostic_test_accuracy_src ~sens ~spec))
    [ ("1.5",      "rho_spec", "`sens` is 1.5");
      ("-0.1",     "rho_spec", "`sens` is -0.1");
      ("rho_sens", "1 + 0.2",  "`spec` is 1.2");
      ("rho_sens", "lab * 2",  "`spec` is 1.8") ]

(** A constant `sens` or `spec` that is not a finite number is E379. *)
let test_diagnostic_test_accuracy_non_finite_rejected () =
  compile_expect_error_code ~code:"E379" ~contains:"not a finite number"
    (diagnostic_test_accuracy_src ~sens:"0 / 0" ~spec:"rho_spec")

(** Constants in [0, 1], both endpoints included, compile, as do parameters
    and lets that are in range. *)
let test_diagnostic_test_accuracy_in_range_ok () =
  List.iter (fun (sens, spec) ->
      ignore (compile_expect_ok (diagnostic_test_accuracy_src ~sens ~spec)))
    [ ("1", "0"); ("0.95", "0.99"); ("rho_sens", "rho_spec"); ("lab", "1 - 0.01") ]

(* gh#1328: one model whose stream's columns, measurement and init block are
   spliced in. `N_tested` is a count, `zpi` a probability, `r` positive, and
   `lab = 0.9` an unindexed let. *)
let probability_arg_src ?(columns = "time : time, y : count")
    ?(init = "S = 999  I = 1") ~measurement () = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    parameters {
      beta     : rate        in [0.001, 5.0]
      gamma    : rate        in [0.01, 1.0]
      zpi      : probability in [0.0, 1.0]
      r        : positive    in [0.1, 100.0]
      N_tested : count       in [10, 10000]
    }
    let lab = 0.9
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    observations {
      y {
        columns       { %s }
        projected = I / (S + I + R)
        emit_schedule = every 1 'weeks
        %s
      }
    }
    init { %s }
    simulate { from = 0 'days  to = 14 'days }
  |} columns measurement init

let e379_count src =
  Compiler.collect_diagnostics ~name:"e379" src
  |> List.filter (fun (d : Diagnostics.diagnostic) -> d.Diagnostics.code = "E379")
  |> List.length

(** A constant probability-valued argument outside [0, 1] is E379 in every
    family that has one, and the message names the family and the argument. *)
let test_probability_args_out_of_range_rejected () =
  List.iter (fun (columns, measurement, contains) ->
      compile_expect_error_code ~code:"E379" ~contains
        (probability_arg_src ~columns ~measurement ()))
    [ ("time : time, y : count",
       "y ~ binomial(n = N_tested, p = 1.5)", "binomial `p`");
      ("time : time, y : count",
       "y ~ bernoulli(p = 0 - 0.2)", "`p` is -0.2");
      ("time : time, y : count",
       "y ~ zero_inflated(base = neg_binomial(mean = 10 * projected, r = r), pi = 1.5)",
       "zero_inflated `pi`");
      ("time : time, y : probability",
       "y ~ beta(mean = lab * 2, concentration = 10)", "beta `mean`");
      ("time : time, y : count",
       "y ~ beta_binomial(n = N_tested, mean = 1.2, concentration = 10)",
       "beta_binomial `mean`") ]

(** The `mean` of `beta` lies in the open interval (0, 1): an endpoint makes a
    continuous Beta shape parameter zero, so both endpoints are E379 ("outside
    (0, 1)"). `beta_binomial` carries exact point-mass limits at `mean = 0` and
    `mean = 1` (gh#1456), so it lies in the closed interval [0, 1] alongside
    `binomial`. gh#1338 / gh#1456 *)
let test_beta_mean_open_interval () =
  List.iter (fun (columns, measurement, contains) ->
      compile_expect_error_code ~code:"E379" ~contains
        (probability_arg_src ~columns ~measurement ()))
    [ ("time : time, y : probability",
       "y ~ beta(mean = 0, concentration = 10)", "`mean` is 0, outside (0, 1)");
      ("time : time, y : probability",
       "y ~ beta(mean = lab + 0.1, concentration = 10)", "`mean` is 1, outside (0, 1)");
      ("time : time, y : count",
       "y ~ beta_binomial(n = N_tested, mean = 0 - 0.1, concentration = 10)",
       "`mean` is -0.1, outside [0, 1]") ];
  (* A value strictly inside compiles for `beta`, and the closed families —
     including `beta_binomial` — accept both endpoints 0 and 1. *)
  ignore (compile_expect_ok (probability_arg_src ~columns:"time : time, y : probability"
    ~measurement:"y ~ beta(mean = 0.5, concentration = 10)" ()));
  ignore (compile_expect_ok (probability_arg_src ~columns:"time : time, y : count"
    ~measurement:"y ~ binomial(n = N_tested, p = 1)" ()));
  ignore (compile_expect_ok (probability_arg_src ~columns:"time : time, y : count"
    ~measurement:"y ~ beta_binomial(n = N_tested, mean = 0, concentration = 10)" ()));
  ignore (compile_expect_ok (probability_arg_src ~columns:"time : time, y : count"
    ~measurement:"y ~ beta_binomial(n = N_tested, mean = 1, concentration = 10)" ()))

(** A `diagnostic_test`'s base `p` is checked as written, not as rewritten:
    with `sens = spec = 0.5` the rewritten `p` is 0.5 whatever the base's. *)
let test_diagnostic_test_base_p_checked_as_written () =
  compile_expect_error_code ~code:"E379" ~contains:"binomial `p` is not a probability"
    (probability_arg_src
       ~measurement:"y ~ diagnostic_test(base = binomial(n = N_tested, p = 0 - 0.1), \
                     sens = 0.5, spec = 0.5)" ())

(** One mistake, one report: `sens = 1.5` is not reported a second time
    through the rewritten `p`. *)
let test_diagnostic_test_sens_reported_once () =
  Alcotest.(check int) "one E379" 1
    (e379_count (probability_arg_src
       ~measurement:"y ~ diagnostic_test(base = binomial(n = N_tested, p = 0.2), \
                     sens = 1.5, spec = 0.9)" ()))

let init_measurement = "y ~ binomial(n = N_tested, p = projected)"

(** An init law's constant probability is checked like a measurement's. *)
let test_init_law_probability_rejected () =
  compile_expect_error_code ~code:"E379"
    ~contains:"initial condition 'I ~ binomial(...)': the binomial `p`"
    (probability_arg_src ~measurement:init_measurement
       ~init:"S = 999  I ~ binomial(n = 10, p = 1.5)" ())

(** Constants in [0, 1], both endpoints included, and parameters compile. *)
let test_probability_args_in_range_ok () =
  List.iter (fun (columns, measurement, init) ->
      ignore (compile_expect_ok (probability_arg_src ~columns ~measurement ~init ())))
    [ ("time : time, y : count", "y ~ binomial(n = N_tested, p = 0)", "S = 999  I = 1");
      ("time : time, y : count", "y ~ bernoulli(p = 1)", "S = 999  I = 1");
      ("time : time, y : count",
       "y ~ zero_inflated(base = neg_binomial(mean = 10 * projected, r = r), pi = zpi)",
       "S = 999  I = 1");
      ("time : time, y : probability", "y ~ beta(mean = lab, concentration = 10)",
       "S = 999  I = 1");
      ("time : time, y : count", init_measurement,
       "S = 999  I ~ binomial(n = 10, p = 1 - lab)") ]

(* ── #[lineage] individual-sampling layer ──────────────────────────────────
   Lexer attribute opener, `#[lineage]` parse (both forms),
   linear-in-parents classifier (accept/reject with E601),
   parent_pool_weights extraction, and identity-tracked-subgraph
   reachability (incl. SIRS cycle). ──────────────────────────────────────── *)

let lineage_of (t : Ir.transition) = t.Ir.lineage

let find_lineage m name =
  match (find_transition m name).Ir.lineage with
  | Some l -> l
  | None   -> Alcotest.failf "transition %s has no lineage annotation" name

(* SEIR with #[lineage] above the transition. *)
let seir_lineage_src ~inline =
  let attr_line = if inline then "  #[lineage] infection : S --> E  @ beta * S * I / N"
                  else "  #[lineage]\n  infection : S --> E  @ beta * S * I / N" in
  Printf.sprintf {|
    compartments { S, E, I, R, V }
    parameters {
      beta : rate  sigma : rate  gamma : rate  nu : rate
      N0 : count  I0 : count
    }
    let N = S + E + I + R + V
    transitions {
%s
      progression : E --> I  @ sigma * E
      recovery    : I --> R  @ gamma * I
      vaccination : S --> V  @ nu * S
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} attr_line

(* (a) Both attribute forms parse and produce identical IR. *)
let test_lineage_parses_both_forms () =
  let m_block  = compile_expect_ok (seir_lineage_src ~inline:false) in
  let m_inline = compile_expect_ok (seir_lineage_src ~inline:true)  in
  (* The infection transition carries a lineage annotation in both. *)
  let lb = find_lineage m_block  "infection" in
  let li = find_lineage m_inline "infection" in
  Alcotest.(check bool) "block form is_lineage_event" true lb.Ir.is_lineage_event;
  Alcotest.(check bool) "inline form is_lineage_event" true li.Ir.is_lineage_event;
  (* Identical IR: the whole transition list must match. *)
  Alcotest.(check bool) "both forms produce identical IR"
    true (m_block.Ir.transitions = m_inline.Ir.transitions);
  (* Ordinary transitions carry no lineage annotation. *)
  Alcotest.(check bool) "recovery has no lineage"
    true (lineage_of (find_transition m_block "recovery") = None)

(* (b) Classifier accepts frequency-dependent β·S·I/N. The denominator
   appearance of I (in N) is exempt; I is the sole linear parent. *)
let test_lineage_accepts_freq_dependent () =
  let m = compile_expect_ok (seir_lineage_src ~inline:false) in
  let l = find_lineage m "infection" in
  let comps = List.map fst l.Ir.parent_pool_weights in
  Alcotest.(check (list string)) "single parent pool I" ["I"] comps

(* (b) Classifier accepts multi-pool β·S·(β_I·I + β_A·A)/N. *)
let multi_pool_src = {|
    compartments { S, E, I, A, R }
    parameters {
      beta : rate  beta_i : probability  beta_a : probability
      sigma : rate  gamma : rate  N0 : count  I0 : count
    }
    let N = S + E + I + A + R
    transitions {
      #[lineage]
      infection : S --> E  @ beta * S * (beta_i * I + beta_a * A) / N
      progression : E --> I  @ sigma * E
      recovery : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days to = 120 'days }
  |}

let test_lineage_accepts_multi_pool () =
  let m = compile_expect_ok multi_pool_src in
  let l = find_lineage m "infection" in
  let comps = List.sort compare (List.map fst l.Ir.parent_pool_weights) in
  Alcotest.(check (list string)) "two parent pools A, I" ["A"; "I"] comps

(* (b) Classifier accepts a stratified contact-matrix rate
   S[a] · Σ_b C[a,b]·I[b]/N[b]. *)
let age_lineage_src = {|
    time_unit = 'days
    compartments { S, E, I, R }
    dimensions { age = [child, adult] }
    stratify(by = age)
    let N_local[a in age] = S[a] + E[a] + I[a] + R[a]
    parameters { beta : rate  sigma : rate  gamma : rate }
    tables { C_age[a: age, b: age] : positive = [[12.0, 4.0], [4.0, 8.0]] }
    transitions {
      #[lineage]
      infection[a in age] : S[a] --> E[a]
        @ beta * S[a] * sum(b in age, C_age[a, b] * I[b] / N_local[b])
      progression[a in age] : E[a] --> I[a]  @ sigma * E[a]
      recovery[a in age]    : I[a] --> R[a]  @ gamma * I[a]
    }
    init { S[child] = 4990  S[adult] = 5000  I[child] = 10 }
    simulate { from = 0 'days  to = 100 'days }
  |}

let test_lineage_accepts_stratified () =
  let m = compile_expect_ok age_lineage_src in
  (* infection_child draws from both I_child and I_adult. *)
  let lc = find_lineage m "infection_child" in
  let comps = List.sort compare (List.map fst lc.Ir.parent_pool_weights) in
  Alcotest.(check (list string)) "infection_child pools" ["I_adult"; "I_child"] comps;
  let la = find_lineage m "infection_adult" in
  let comps_a = List.sort compare (List.map fst la.Ir.parent_pool_weights) in
  Alcotest.(check (list string)) "infection_adult pools" ["I_adult"; "I_child"] comps_a

(* (c) Classifier rejects β·S·(I+ι)^α/N with E601, pointing at the
   nonlinear subterm. *)
let test_lineage_rejects_nonlinear_e601 () =
  let src = {|
    compartments { S, E, I, R }
    parameters {
      beta : rate  sigma : rate  gamma : rate
      alpha : positive  iota : count  N0 : count  I0 : count
    }
    let N = S + E + I + R
    transitions {
      #[lineage]
      infection : S --> E  @ beta * S * (I + iota)^alpha / N
      progression : E --> I  @ sigma * E
      recovery : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days to = 120 'days }
  |} in
  (* Error code E601 fires, and the message names the nonlinear subterm. *)
  compile_expect_error_code ~code:"E601" ~contains:"I + iota" src

(* gh#1204: a product of two parent references is not linear in the parents.
   The weights are read off as derivatives, so for I * I the weight of I is
   2·β·S·I/N² and weight × count is twice the rate; for I * A each pool gets
   the whole rate. Both are E601, naming the product. *)
let lineage_rate_src rate = Printf.sprintf {|
    compartments { S, I, A, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + A + R
    transitions {
      #[lineage]
      infection : S --> I  @ %s
      recovery  : I --> R  @ gamma * I
      clearance : A --> R  @ gamma * A
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} rate

let test_lineage_rejects_product_of_parents_e601 () =
  (* The issue's reproduction: quadratic in I. *)
  compile_expect_error_code ~code:"E601" ~contains:"beta * S * I * I"
    (lineage_rate_src "beta * S * I * I / (N * N)");
  (* Two different parents in one product. *)
  compile_expect_error_code ~code:"E601" ~contains:"of 'A'"
    (lineage_rate_src "beta * S * I * A / (N * N)");
  (* A sum of parents times a parent. *)
  compile_expect_error_code ~code:"E601" ~contains:"of 'I'"
    (lineage_rate_src "beta * S * ((I + A) * I) / (N * N)");
  (* A normaliser multiplied back into the numerator reads every parent
     again there: only a denominator is a frozen normaliser. *)
  compile_expect_error_code ~code:"E601" ~contains:"of 'I'"
    (lineage_rate_src "beta * (S / N) * (I / N) * N")

(* The product rule still admits what is linear: a parent times sources,
   parameters and normalisers, a sum of parents times a coefficient, and a
   parent that also appears in the denominator. *)
let test_lineage_product_with_one_parent_still_accepted () =
  List.iter (fun rate ->
    let m = compile_expect_ok (lineage_rate_src rate) in
    ignore (find_lineage m "infection"))
    [ "beta * S * I / N";
      "beta * S * S * I / (N * N)";
      "beta * S * (I + A) / N";
      "beta * (S / N) * (I / N)" ]

(* (d) parent_pool_weights extraction emits the expected weight ASTs.
   For β·S·I/N (N = S+E+I+R+V), weight(I) = β·S/N. *)
let test_lineage_weight_freq_dependent () =
  let m = compile_expect_ok (seir_lineage_src ~inline:false) in
  let l = find_lineage m "infection" in
  let open Ir in
  let expected =
    BinOp { op = Div;
            left  = BinOp { op = Mul; left = Param "beta"; right = Pop "S" };
            right = PopSum ["S"; "E"; "I"; "R"; "V"] }
  in
  match l.parent_pool_weights with
  | [("I", w)] ->
    Alcotest.(check bool) "weight(I) = beta*S/N" true (w = expected)
  | other ->
    Alcotest.failf "expected single I weight, got %d pools" (List.length other)

(* A conditional whose predicate reads no parent is linear in the parents
   when its branches are: the predicate picks a branch without regard to the
   parent counts. The weight is the conditional of the branches' weights,
   with the predicate of the rate (gh#1276). *)
let lineage_if_src rate = Printf.sprintf {|
    compartments { S, E, I, R, V }
    parameters { beta : rate  sigma : rate  gamma : rate  N0 : count  I0 : count  K : count }
    let N = S + E + I + R + V
    transitions {
      #[lineage]
      infection : S --> E  @ %s
      progression : E --> I  @ sigma * E
      recovery    : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} rate

let test_lineage_parent_free_if_is_linear () =
  let m = compile_expect_ok (lineage_if_src "if t > 10 then beta * S * I / N else 0") in
  let l = find_lineage m "infection" in
  let open Ir in
  let pred = match (find_transition m "infection").rate with
    | Cond { pred; _ } -> pred
    | _ -> Alcotest.fail "the rate should be a conditional" in
  let expected =
    Cond { pred;
           then_ = BinOp { op = Div;
                           left  = BinOp { op = Mul; left = Param "beta"; right = Pop "S" };
                           right = PopSum ["S"; "E"; "I"; "R"; "V"] };
           else_ = Const 0.0 } in
  match l.parent_pool_weights with
  | [("I", w)] ->
    Alcotest.(check bool) "weight(I) = if t > 10 then beta*S/N else 0" true (w = expected)
  | other ->
    Alcotest.failf "expected the single parent I, got %d pools" (List.length other)

(* A predicate that reads a parent still makes the conditional a nonlinear
   use, in a numerator or a denominator of the predicate. *)
let test_lineage_if_reading_a_parent_is_e601 () =
  compile_expect_error_code ~code:"E601" ~contains:"of 'I'"
    (lineage_if_src "if I > 10 then beta * S * I / N else 0");
  compile_expect_error_code ~code:"E601" ~contains:"of 'I'"
    (lineage_if_src "if S / (K + I) > 0.5 then beta * S * I / N else 0")

(* (d) Multi-pool weights: weight(I) = β·β_I·S/N, weight(A) = β·β_A·S/N. *)
let test_lineage_weight_multi_pool () =
  let m = compile_expect_ok multi_pool_src in
  let l = find_lineage m "infection" in
  let open Ir in
  let denom = PopSum ["S"; "E"; "I"; "A"; "R"] in
  let expect_for p =
    (* β·S·p / N, with the multiplication associated as ((β*S)*p). *)
    BinOp { op = Div;
            left  = BinOp { op = Mul;
                            left  = BinOp { op = Mul; left = Param "beta"; right = Pop "S" };
                            right = Param p };
            right = denom }
  in
  let wi = List.assoc "I" l.parent_pool_weights in
  let wa = List.assoc "A" l.parent_pool_weights in
  Alcotest.(check bool) "weight(I) = beta*S*beta_i/N" true (wi = expect_for "beta_i");
  Alcotest.(check bool) "weight(A) = beta*S*beta_a/N" true (wa = expect_for "beta_a")

(* (e) Identity-tracked subgraph: SEIR with #[lineage] on S→E tracks
   {E, I, R}; S and V are untracked. *)
let test_lineage_identity_subgraph_seir () =
  let m = compile_expect_ok (seir_lineage_src ~inline:false) in
  Alcotest.(check (list string)) "tracked = E,I,R"
    ["E"; "I"; "R"] m.Ir.identity_tracked_compartments

(* (e) Cyclic SIRS: R→S waning pulls S into the tracked set without
   infinite recursion; all of S,I,R tracked. *)
let test_lineage_identity_subgraph_sirs_cycle () =
  let src = {|
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  omega : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      #[lineage]
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
      waning    : R --> S  @ omega * R
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  let m = compile_expect_ok src in
  Alcotest.(check (list string)) "SIRS cycle tracks S,I,R"
    ["S"; "I"; "R"] m.Ir.identity_tracked_compartments

(* No #[lineage] anywhere ⇒ inert: empty identity set, no lineage on any
   transition. *)
let test_lineage_inert_when_absent () =
  let m = compile_expect_ok {|
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  Alcotest.(check (list string)) "no tracked compartments" [] m.Ir.identity_tracked_compartments;
  Alcotest.(check bool) "infection has no lineage"
    true (lineage_of (find_transition m "infection") = None)

(* Lexer: unknown attribute name is a hard error (E110), not a silent
   no-op. *)
let test_lineage_unknown_attribute_e110 () =
  let src = {|
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      #[transmission]
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  compile_expect_error_code ~code:"E110" ~contains:"transmission" src

(* `origin = date(...)` emits both the string and
   the compiler-derived numeric `origin_rata_die`, and `instant`/`duration`
   param kinds round-trip into the IR. The rata-die integer must equal the
   shared `days_of_date` formula (= Rust `caltime::rata_die`), so the runtime
   can read it without re-parsing the origin string. *)
let test_origin_rata_die_emitted () =
  let m = compile_expect_ok {|
    origin = date("2020-02-28")
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count
                 tau : instant  gen : duration }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  Alcotest.(check (option string)) "origin string preserved"
    (Some "2020-02-28") m.Ir.origin;
  (* days_of_date 2020 2 28 — the shared proleptic-Gregorian day number. *)
  let expected = Expander.days_of_date 2020 2 28 in
  Alcotest.(check (option int)) "origin_rata_die = days_of_date"
    (Some expected) m.Ir.origin_rata_die;
  let kind_of n =
    Option.map Ir.param_kind_name
      (List.find (fun (p : Ir.parameter) -> p.name = n) m.Ir.parameters).param_kind in
  Alcotest.(check (option string)) "tau is instant" (Some "instant") (kind_of "tau");
  Alcotest.(check (option string)) "gen is duration" (Some "duration") (kind_of "gen")

let test_origin_absent_no_rata_die () =
  (* No origin → origin_rata_die is None. *)
  let m = compile_expect_ok {|
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  Alcotest.(check (option string)) "no origin" None m.Ir.origin;
  Alcotest.(check (option int)) "no origin_rata_die" None m.Ir.origin_rata_die

(* ── Typed time: anchored-mode rules ───────────────────────────────────────
   Rules tested below:
     E320 — time_unit = 'months/'years under `origin = date(...)`.
     E321 — Instant + CalendarDuration (literal or `let`-laundered).
     E322 — Calendar duration in recurring schedule `every`/`from`/`to`.
     E323 — Bare-numeric entries inside `on=[...]` of a periodic forcing
            in anchored mode.
     W324 — Bare-numeric `simulate.from` / `simulate.to` in anchored mode.
     W325 — Bare-numeric `at [...]` schedule entries in anchored mode. *)

(* Compile a snippet that's expected to succeed, returning the compile
   detail so we can inspect emitted warnings/info. *)
let compile_with_diags src =
  Diagnostics.json_errors_mode := false;
  let result = Compiler.compile_detail_result ~name:"t" src in
  match result with
  | Ok d -> Ok d
  | Error e -> Error e

let diags_of_detail (d : Compiler.compile_detail) =
  List.rev d.Compiler.ctx.Expander.diags.Diagnostics.diags

(* Assert that compilation of `src` succeeds and emits a diagnostic with
   given code. Returns the matching diagnostic. *)
let expect_diag ?(severity = Diagnostics.Warning) ~code src =
  match compile_with_diags src with
  | Error e -> Alcotest.failf "expected compile success but got: %s" e
  | Ok d ->
    let ds = diags_of_detail d in
    let matches = List.filter (fun (x : Diagnostics.diagnostic) ->
      x.code = code && x.severity = severity) ds in
    (match matches with
     | [] ->
       let codes = String.concat ", "
         (List.map (fun (x : Diagnostics.diagnostic) -> x.code) ds) in
       Alcotest.failf "expected %s diagnostic but only got: [%s]" code codes
     | d :: _ -> d)

(* Assert that compilation of `src` fails with an error code. *)
let expect_error_code ?(contains = "") ~code src =
  compile_expect_error_code ~code ~contains src

let assert_hint_contains ~needle (d : Diagnostics.diagnostic) =
  match d.hint with
  | None -> Alcotest.failf "expected diagnostic %s to carry a hint" d.code
  | Some h ->
    if not (contains_substring ~needle h) then
      Alcotest.failf "expected hint to contain %S, got: %s" needle h

(* ── Positive cases (must compile) ──────────────────────────────────────── *)

let test_typed_time_pos_5months_table_value () =
  (* Affine duration literal `5 'months` as a table value compiles —
     it's just a length, not a step from a date. *)
  let m = compile_expect_ok {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, I, R }
    stratify(by = age)
    tables {
      delay_by_age[age] : duration 'months = [3, 6]
    }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N[a in age] = S[a] + I[a] + R[a]
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a] * I[a] / N[a]
      recovery[a in age]  : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = N0  I[a in age] = I0 }
    simulate { from = 0 'days  to = 60 'days }
  |} in
  ignore m

let test_typed_time_pos_per_month_rate_in_anchored () =
  (* Per-month rate parameters work in anchored mode — the expander
     converts at compile time via the affine month constant. *)
  let m = compile_expect_ok {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, I, R }
    parameters {
      beta  : rate
      gamma : rate
      N0 : count  I0 : count
    }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  ignore m

let test_typed_time_pos_simulate_to_months_oneshot () =
  (* `simulate { to }` is an instant position, so `to = 600 'months` denotes
     `origin + 600 'months`: one calendar step from a date, which the one-step
     calendar rule resolves to `add_calendar_months(origin, 600)`, the date
     1941-01-01, not a one-shot affine conversion (18262.125 days from
     1891-01-01, half a day short of that date);
     docs/dev/proposals/2026-11-16-calendar-durations-by-position.md §6. *)
  let src = {|
    time_unit = 'days
    origin = date("1891-01-01")
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 600 'months }
  |} in
  let m = compile_expect_ok src in
  Alcotest.(check (float 0.0)) "t_end = date(\"1941-01-01\")" 18262.0
    m.Ir.simulation.Ir.t_end

let test_typed_time_pos_duration_param_bounds_with_months () =
  (* `delay : duration in [1 'months, 6 'months]` parses and stays
     Exact — the bound's month-spelling is harmless shorthand,
     never leaking to uses of `delay`. *)
  let m = compile_expect_ok {|
    time_unit = 'days
    origin = date("2020-02-24")
    compartments { S, I, R }
    parameters {
      beta  : rate
      gamma : rate
      tau   : instant  in [0 'days, 120 'days]
      delay : duration in [1 'months, 6 'months]
      N0    : count
      I0    : count
    }
    let N = S + I + R
    let landmark = tau + delay
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
      seed      :    --> I @ if t > landmark then 0.1 else 0.0
    }
    init { S = N0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  (* `delay` is recorded as duration kind. *)
  let kind_of n =
    Option.map Ir.param_kind_name
      (List.find (fun (p : Ir.parameter) -> p.name = n) m.Ir.parameters).param_kind in
  Alcotest.(check (option string)) "delay is duration" (Some "duration") (kind_of "delay")

let test_typed_time_pos_unanchored_months_axis () =
  (* dacca shape: unanchored, `time_unit = 'months`, per-month rates,
     month-span durations. Stays legal — E320 only fires in
     anchored mode. *)
  let m = compile_expect_ok {|
    time_unit = 'months
    compartments { S, I, R }
    parameters {
      beta  : rate
      gamma : rate
      N0 : count  I0 : count
    }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0  to = 600 }
  |} in
  Alcotest.(check string) "time_unit stored as months" "months" m.Ir.time_unit

(* ── Negative cases (must error or warn) ───────────────────────────────── *)

let test_typed_time_e321_date_plus_months_rejected () =
  expect_error_code
    ~code:"E321"
    ~contains:"calendar duration"
    {|
      time_unit = 'days
      origin = date("2020-02-24")
      compartments { S, I, R }
      parameters {
        beta : rate  gamma : rate  N0 : count  I0 : count
      }
      let landmark = date("2020-02-24") + 6 'months
      let N = S + I + R
      transitions {
        infection : S --> I @ beta * S * I / N
        recovery  : I --> R @ gamma * I
      }
      init { S = N0 - I0  I = I0 }
      simulate { from = 0 'days  to = 120 'days }
    |}

let test_typed_time_e321_laundered_through_let () =
  (* Laundered case: `let d = 6 'months; date(...) - d`. The let-
     body's classifier (TCalendar) flows through `classify`'s let-
     lookup. *)
  expect_error_code
    ~code:"E321"
    ~contains:"calendar duration"
    {|
      time_unit = 'days
      origin = date("2020-02-24")
      compartments { S, I, R }
      parameters {
        beta : rate  gamma : rate  N0 : count  I0 : count
      }
      let d = 6 'months
      let landmark = date("2020-02-24") + d
      let N = S + I + R
      transitions {
        infection : S --> I @ beta * S * I / N
        recovery  : I --> R @ gamma * I
      }
      init { S = N0 - I0  I = I0 }
      simulate { from = 0 'days  to = 120 'days }
    |}

let test_typed_time_e321_hint_text () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"t" {|
    time_unit = 'days
    origin = date("2020-02-24")
    compartments { S, I, R }
    parameters {
      beta : rate  gamma : rate  N0 : count  I0 : count
    }
    let landmark = date("2020-02-24") + 6 'months
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected error"
  | Error e ->
    (* Hint text must mention `add_calendar_months` and `'days`. *)
    Alcotest.(check bool) "hint mentions add_calendar_months"
      true (contains_substring ~needle:"add_calendar_months" e);
    Alcotest.(check bool) "hint mentions days affine span"
      true (contains_substring ~needle:"'days" e)

(* Compile a model whose only fault is `date(...) + <n> '<unit>`, and
   return the rendered error text so the hint can be inspected. *)
let e321_error_for ~offset =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"t" (Printf.sprintf {|
    time_unit = 'days
    origin = date("2020-02-24")
    compartments { S, I, R }
    parameters {
      beta : rate  gamma : rate  N0 : count  I0 : count
    }
    let landmark = date("2020-02-24") + %s
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} offset) in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.failf "expected E321 for offset %s" offset
  | Error e -> e

(* gh#843: the affine-span suggestion must be derived from the literal.
   A frozen suggestion sent a modeller writing `5 'years` a 152-day
   horizon — 12x short, in a model that then compiles and runs. Both
   units are asserted here so the two cannot drift apart again. *)
let test_typed_time_e321_hint_span_matches_unit () =
  let months = e321_error_for ~offset:"5 'months" in
  let years  = e321_error_for ~offset:"5 'years" in
  (* 5 x 365.2425/12 = 152.18 days; 5 x 365.2425 = 1826.21 days. *)
  Alcotest.(check bool) "months hint suggests 152 'days"
    true (contains_substring ~needle:"152 'days" months);
  Alcotest.(check bool) "months hint says what it converted"
    true (contains_substring ~needle:"5 'months" months);
  Alcotest.(check bool) "years hint suggests 1826 'days"
    true (contains_substring ~needle:"1826 'days" years);
  Alcotest.(check bool) "years hint says what it converted"
    true (contains_substring ~needle:"5 'years" years);
  (* The months day-count must not appear in the years hint at all —
     that substring is exactly what the frozen hint emitted. *)
  Alcotest.(check bool) "years hint does not carry the months span"
    false (contains_substring ~needle:"152 'days" years)

(* gh#843, the other half of the same sentence: the calendar-exact
   suggestion must name the primitive matching the literal's unit. A
   modeller told `add_calendar_months(d, N)` for `5 'years` who pastes
   it gets five months — the identical 12x-short horizon the affine
   span fix above exists to prevent, in the neighbouring clause. *)
let test_typed_time_e321_hint_exact_fn_matches_unit () =
  let months = e321_error_for ~offset:"5 'months" in
  let years  = e321_error_for ~offset:"5 'years" in
  Alcotest.(check bool) "months hint names add_calendar_months"
    true (contains_substring ~needle:"add_calendar_months(d, N)" months);
  Alcotest.(check bool) "years hint names add_calendar_years"
    true (contains_substring ~needle:"add_calendar_years(d, N)" years);
  (* The months primitive must not appear in the years hint at all —
     naming it is the paste that costs twelve months. *)
  Alcotest.(check bool) "years hint does not name add_calendar_months"
    false (contains_substring ~needle:"add_calendar_months" years);
  (* A mixed offset has no single right primitive, so it keeps the
     months default rather than guessing. *)
  let mixed = e321_error_for ~offset:"(1 'years + 2 'months)" in
  Alcotest.(check bool) "mixed offset keeps the months default"
    true (contains_substring ~needle:"add_calendar_months(d, N)" mixed)

(* The count is derived too, not just the unit: a frozen hint answered
   every month-valued offset with the same 152 days. *)
let test_typed_time_e321_hint_span_matches_count () =
  let two = e321_error_for ~offset:"2 'months" in
  Alcotest.(check bool) "2 'months suggests 61 'days"
    true (contains_substring ~needle:"61 'days" two);
  Alcotest.(check bool) "2 'months does not suggest 152 'days"
    false (contains_substring ~needle:"152 'days" two)

(* A `let`-laundered offset folds to the same span as the literal, and
   the parenthetical names the duration rather than the binding — `d`
   would tell a reader nothing to check the conversion against. *)
let test_typed_time_e321_hint_span_through_let () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"t" {|
    time_unit = 'days
    origin = date("2020-02-24")
    compartments { S, I, R }
    parameters {
      beta : rate  gamma : rate  N0 : count  I0 : count
    }
    let d = 6 'months
    let landmark = date("2020-02-24") + d
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E321"
  | Error e ->
    (* 6 x 365.2425/12 = 182.6 days. *)
    Alcotest.(check bool) "laundered offset still folds to 183 'days"
      true (contains_substring ~needle:"183 'days" e);
    Alcotest.(check bool) "parenthetical names the duration, not the binding"
      true (contains_substring ~needle:"6 'months" e)

(* When the offset is not a compile-time constant there is no span to
   suggest. The hint must fall back to the rule rather than invent a
   number: a pasted wrong span compiles and runs. *)
let test_typed_time_e321_hint_no_span_when_not_constant () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"t" {|
    time_unit = 'days
    origin = date("2020-02-24")
    compartments { S, I, R }
    parameters {
      beta : rate  gamma : rate  N0 : count  I0 : count  k : count
    }
    let landmark = date("2020-02-24") + k * 1 'months
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E321"
  | Error e ->
    Alcotest.(check bool) "E321 still fires"
      true (contains_substring ~needle:"E321" e);
    Alcotest.(check bool) "hint suggests no concrete span"
      false (contains_substring ~needle:"affine span use" e);
    Alcotest.(check bool) "hint still points at 'days/'weeks"
      true (contains_substring ~needle:"'days" e);
    (* Folding for the hint must not emit a second diagnostic. *)
    Alcotest.(check bool) "no E401 from the hint's fold"
      false (contains_substring ~needle:"E401" e)

(* ── E360: arithmetic that has no meaning on an instant (gh#1070) ───────
   Under an origin an instant is a point on the calendar. Only an exact
   duration may move it, and only the difference of two instants is a
   duration. Each of the forms below compiled before gh#1070 and folded
   to a number that is not a date of anything. *)

(* An anchored SIR model with one scheduled intervention at [at]. *)
let instant_arith_model ?(extra_params = "") ?(lets = "") ?(rate_extra = "") at =
  Printf.sprintf {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate %s }
    %s
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)%s
      recovery  : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    interventions {
      bump : transfer(fraction = 0.1, from = S, to = R) at [%s]
    }
    simulate { from = date("2020-01-01")  to = date("2021-01-01") }
  |} extra_params lets rate_extra at

let test_e360_instant_plus_instant () =
  expect_error_code ~code:"E360" ~contains:"adds two instants"
    (instant_arith_model {|date("2020-03-01") + date("2020-04-01")|})

let test_e360_scalar_times_instant () =
  expect_error_code ~code:"E360" ~contains:"scales an instant"
    (instant_arith_model {|2 * date("2020-03-01")|})

let test_e360_duration_minus_instant () =
  expect_error_code ~code:"E360" ~contains:"subtracts an instant"
    (instant_arith_model {|7 'days - date("2020-03-01")|})

let test_e360_instant_plus_bare_number () =
  expect_error_code ~code:"E360" ~contains:"bare number"
    (instant_arith_model {|date("2020-03-01") + 5|})

(* The laundered spelling is the same form: `let` references classify
   through their bodies, as they do for E321. The control is the same
   model with the legal `a - origin`, so the refusal is E360's alone. *)
let laundered_model op =
  instant_arith_model
    ~lets:(Printf.sprintf
             {|let a = date("2020-03-01")  let span = a %s origin|} op)
    {|date("2020-03-01")|}

let test_e360_instant_plus_instant_through_let () =
  let _ = compile_expect_ok (laundered_model "-") in
  expect_error_code ~code:"E360" ~contains:"adds two instants"
    (laundered_model "+")

(* Instant − Instant is an exact duration and stays legal, including as
   the offset that moves another instant. *)
let test_e360_instant_minus_instant_allowed () =
  let _ = compile_expect_ok
    (instant_arith_model
       {|origin + (date("2020-04-01") - date("2020-03-01"))|}) in
  ()

(* Model time `t` is not classified as an instant, so `t0 - t` is not
   known to be one either. A rate that scales it must not be refused:
   only a definite instant is checked. *)
let test_e360_scaled_offset_from_model_time_allowed () =
  let _ = compile_expect_ok
    (instant_arith_model
       ~extra_params:"t0 : instant  k : rate"
       ~rate_extra:" * exp(k * (t0 - t))"
       {|date("2020-03-01")|}) in
  ()

(* The offset is judged by its dimension, not its spelling: any constant
   with no unit is read silently in `time_unit`, so `5 * 2` is the same
   refusal as `5`. The control `2 * 3 'days` carries a unit and is legal. *)
let test_e360_unitless_constant_expression_offset () =
  let _ = compile_expect_ok
    (instant_arith_model {|date("2020-03-01") + 2 * 3 'days|}) in
  expect_error_code ~code:"E360" ~contains:"bare number"
    (instant_arith_model {|date("2020-03-01") + 5 * 2|});
  expect_error_code ~code:"E360" ~contains:"bare number"
    (instant_arith_model {|date("2020-03-01") + 0.5 * 10|})

(* A sum of instants is the n-ary form of Instant + Instant. The control is
   one indexed instant on its own, which is legal. *)
let sum_of_instants_model at =
  Printf.sprintf {|
    time_unit = 'days
    origin = date("2020-01-01")
    dimensions { age = [young, old] }
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  t0[age] : instant }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    interventions {
      bump : transfer(fraction = 0.1, from = S, to = R) at [%s]
    }
    simulate { from = date("2020-01-01")  to = date("2021-01-01") }
  |} at

let test_e360_sum_of_instants () =
  let _ = compile_expect_ok (sum_of_instants_model "t0[young]") in
  expect_error_code ~code:"E360" ~contains:"adds instants"
    (sum_of_instants_model "sum(a in age, t0[a])")

(* One malformed term is one diagnostic. `t0 + 5` is refused for its bare
   offset; the enclosing product must not be refused again as a scaled
   instant, which would print the whole rate as the culprit. *)
let test_e360_one_diagnostic_per_malformed_term () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"t"
    (instant_arith_model ~extra_params:"t0 : instant"
       ~rate_extra:" * (t0 + 5)" {|date("2020-03-01")|}) in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E360"
  | Error e ->
    Alcotest.(check int) "exactly one E360" 1
      (count_substring ~needle:{|"code":"E360"|} e);
    Alcotest.(check bool) "the one names the bare number" true
      (contains_substring ~needle:"bare number" e)

(* gh#1096: `value_at`'s time argument is a time position, so E360 and
   E321 reach it as they reach an `at [...]` entry. Before the fix the
   `quantities { }` block was not walked, and each of these compiled. *)
let value_at_model time =
  Printf.sprintf {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate }
    transitions {
      infection : S --> I @ beta * S * I / (S + I + R)
      recovery  : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    quantities { q = value_at(I, %s) }
    simulate { from = date("2020-01-01")  to = date("2021-01-01") }
  |} time

let test_gh1096_value_at_time_is_typed () =
  let _ = compile_expect_ok (value_at_model {|date("2020-03-01") + 7 'days|}) in
  expect_error_code ~code:"E360" ~contains:"adds two instants"
    (value_at_model {|date("2020-03-01") + date("2020-04-01")|});
  expect_error_code ~code:"E360" ~contains:"scales an instant"
    (value_at_model {|2 * date("2020-03-01")|});
  expect_error_code ~code:"E360" ~contains:"bare number"
    (value_at_model {|date("2020-03-01") + 5|});
  (* One calendar step resolves (the one-step calendar rule); a step mixed with
     days does not. *)
  let _ = compile_expect_ok (value_at_model {|date("2020-03-01") + 6 'months|}) in
  expect_error_code ~code:"E321" ~contains:"quantity 'q'"
    (value_at_model {|date("2020-03-01") + 6 'months + 1 'days|})

(* gh#1096: a conditional in a time position must not mix an instant and a
   duration. Taking the upper bound of the two branches reported an
   instant and let the form through. Two instants, or two durations, are
   legal. *)
let test_gh1096_conditional_mixes_instant_and_duration () =
  let _ = compile_expect_ok
    (instant_arith_model
       {|if 1 > 0 then date("2020-03-01") else date("2020-04-01")|}) in
  let _ = compile_expect_ok
    (instant_arith_model {|origin + (if 1 > 0 then 5 'days else 7 'days)|}) in
  expect_error_code ~code:"E360" ~contains:"an instant and a duration"
    (instant_arith_model
       {|if 1 > 0 then date("2020-03-01") else 5 'days|});
  expect_error_code ~code:"E360" ~contains:"an instant and a duration"
    (value_at_model {|if 1 > 0 then 5 'days else date("2020-03-01")|})

let test_typed_time_e320_time_unit_months_with_origin_rejected () =
  expect_error_code
    ~code:"E320"
    ~contains:"time_unit"
    {|
      time_unit = 'months
      origin = date("2020-01-01")
      compartments { S, I, R }
      parameters {
        beta : rate  gamma : rate  N0 : count  I0 : count
      }
      let N = S + I + R
      transitions {
        infection : S --> I @ beta * S * I / N
        recovery  : I --> R @ gamma * I
      }
      init { S = N0 - I0  I = I0 }
      simulate { from = 0  to = 600 }
    |}

let test_typed_time_e320_hint_text () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"t" {|
    time_unit = 'years
    origin = date("2020-01-01")
    compartments { S, I, R }
    parameters {
      beta : rate  gamma : rate  N0 : count  I0 : count
    }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0  to = 5 }
  |} in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected error"
  | Error e ->
    Alcotest.(check bool) "hint mentions time_unit = 'days suggestion"
      true (contains_substring ~needle:"'days" e);
    Alcotest.(check bool) "hint warns about silent-shift trap"
      true (contains_substring ~needle:"silently" e)

let test_typed_time_e322_calendar_cadence_in_recurring () =
  (* `every = 1 'months` inside a recurring intervention schedule
     under origin = date(...) is a calendar cadence and rejected. *)
  expect_error_code
    ~code:"E322"
    ~contains:"calendar"
    {|
      time_unit = 'days
      origin = date("2020-01-01")
      compartments { S, V }
      parameters {
        N0 : count
      }
      transitions {
        leak : S --> V @ 0.0 'per_day * S
      }
      interventions {
        vacc : transfer(from = S, to = V, fraction = 0.1) {
          every = 1 'months
        }
      }
      init { S = N0 }
      simulate { from = 0 'days  to = 120 'days }
    |}

let test_typed_time_e322_unanchored_months_cadence_ok () =
  (* In unanchored mode the same `every = 1 'months` is fine —
     E322 does not apply without an origin. *)
  let _m = compile_expect_ok {|
    time_unit = 'days
    compartments { S, V }
    parameters {
      N0 : count
    }
    transitions {
      leak : S --> V @ 0.0 'per_day * S
    }
    interventions {
      vacc : transfer(from = S, to = V, fraction = 0.1) {
        every = 1 'months
      }
    }
    init { S = N0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  ()

(* gh#1088: the output block's `every` is a recurring cadence too. Under
   an origin `every = 1 'months` would otherwise fold to a fixed
   30.436875-day step whose grid drifts off the month boundaries. *)
let output_every_src ?(origin = {|origin = date("2020-01-01")|}) every =
  Printf.sprintf {|
    time_unit = 'days
    %s
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 365 'days }
    output { trajectories { every = %s } }
  |} origin every

let test_gh1088_calendar_output_cadence_rejected () =
  List.iter (fun every ->
    expect_error_code ~code:"E322" ~contains:"calendar"
      (output_every_src every))
    [ "1 'months"; "1 'years" ]

let test_gh1088_exact_output_cadence_ok () =
  (* A fixed cadence under an origin still compiles, and without an
     origin a calendar cadence is fine (E322 applies only under an origin). *)
  let _ = compile_expect_ok (output_every_src "7 'days") in
  let _ = compile_expect_ok (output_every_src ~origin:"" "1 'months") in
  ()

(* gh#1120: an `every … at_day …` offset is a fixed span from the start of
   each period, folded to one number. Under an origin `at_day 1 'months`
   would otherwise compile to 30.436875 days (longer than a 30-day period)
   with no diagnostic. It is a recurring-schedule field like `every`/`from`/
   `to`, so it is E322. *)
let at_day_src ?(origin = {|origin = date("2020-01-01")|}) ?(lets = "") day =
  Printf.sprintf {|
    time_unit = 'days
    %s
    %s
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    interventions {
      boost : add(I, 5) every 30 'days at_day %s
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 365 'days }
  |} origin lets day

let test_gh1120_calendar_at_day_rejected () =
  List.iter (fun day ->
    expect_error_code ~code:"E322" ~contains:"at_day" (at_day_src day))
    [ "1 'months"; "1 'years" ];
  (* The laundered form is caught too: `classify` follows `let`. *)
  expect_error_code ~code:"E322" ~contains:"at_day"
    (at_day_src ~lets:"let d = 1 'months" "d")

let test_gh1120_exact_at_day_ok () =
  (* A fixed offset under an origin still compiles, and without an origin
     a calendar offset is fine (E322 applies only under an origin). *)
  let _ = compile_expect_ok (at_day_src "5 'days") in
  let _ = compile_expect_ok (at_day_src ~origin:"" "1 'months") in
  ()

(* gh#1069: a `covers` width is a fixed span, so a calendar width
   (`'months`/`'years`) under an origin would attribute every row the same
   30.436875 (or 365.2425) days whatever month it falls in. Each form is
   refused with E321, and the hint names the window columns, which state a
   per-row period exactly. *)
let covers_src ?(origin = {|origin = date("2020-01-01")|}) ?(lets = "") covers =
  Printf.sprintf {|
    time_unit = 'days
    %s
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  rho : probability  N0 : count  I0 : count }
    let N = S + I + R
    %s
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 365 'days }
    observations {
      cases {
        columns       { time : time, cases : count }
        covers        = %s
        projected     = incidence(recovery)
        emit_schedule = every 30 'days
        cases         ~ poisson(rate = rho * projected)
      }
    }
  |} origin lets covers

let test_gh1069_calendar_covers_width_rejected () =
  List.iter (fun covers ->
    expect_error_code ~code:"E321" ~contains:"window_start"
      (covers_src covers))
    [ "closing_at(time, 1 'months)";
      "starting_on(time, 1 'months)";
      "ending_on(time, 1 'months)";
      "closing_at(time, 1 'years)" ]
  (* A `let`-bound width is not tested here: E349 already refuses any
     identifier as a `covers` width (a fixed `let w = 7 'days` too), and its
     hint also names `window_start`, so a `~contains` check could not tell
     the two diagnostics apart. *)

let test_gh1069_exact_covers_width_ok () =
  (* A fixed width under an origin still compiles; and without an origin a
     calendar width is an average length, as for every other anchored-only
     calendar rule (E321/E322 are vacuous unanchored). *)
  let _ = compile_expect_ok (covers_src "closing_at(time, 7 'days)") in
  let _ = compile_expect_ok (covers_src ~origin:"" "closing_at(time, 1 'months)") in
  ()

let test_typed_time_e323_bare_numeric_on_periodic_anchored () =
  (* Bare-numeric entries in `on=[7:100]` inside a periodic forcing
     under an anchored model: hard error. *)
  expect_error_code
    ~code:"E323"
    ~contains:"on="
    {|
      time_unit = 'days
      origin = date("2020-01-01")
      compartments { S, I, R }
      parameters {
        beta0 : rate  gamma : rate
        N0 : count  I0 : count
      }
      forcing {
        school : periodic 'ratio {
          period = 365 'days
          step   = 1 'days
          on     = [7:100, 115:199, 252:300, 308:356]
        }
      }
      let N = S + I + R
      transitions {
        infection : S --> I @ beta0 * school(t) * S * I / N
        recovery  : I --> R @ gamma * I
      }
      init { S = N0 - I0  I = I0 }
      simulate { from = 0 'days  to = 120 'days }
    |}

(* gh#1135: a range-form periodic forcing whose `on` range is reversed
   (lo > hi) used to compile to a forcing that is 0 in every bin. *)
let gh1135_periodic_on_model on =
  Printf.sprintf {|
    time_unit = 'days
    compartments { S, I }
    parameters { beta : rate  N0 : count }
    forcing {
      school : periodic 'ratio {
        period = 365 'days
        step   = 1 'days
        on     = [%s]
      }
    }
    transitions { inf : S --> I @ beta * school * S }
    init { S = N0 }
    simulate { from = 0 'days  to = 30 'days }
  |} on

let test_gh1135_periodic_on_reversed_range_rejected () =
  compile_expect_error_code ~code:"E406" ~contains:"100:7"
    (gh1135_periodic_on_model "100 'days : 7 'days")

let test_gh1135_periodic_on_single_bin_range_ok () =
  (* lo = hi is a one-bin range, not a reversed one. *)
  let m = compile_expect_ok
      (gh1135_periodic_on_model "7 'days : 7 'days, 20 'days : 22 'days") in
  match (List.hd m.time_functions).kind with
  | Ir.Periodic p ->
    let on_bins =
      List.filter (function Ir.Const 1.0 -> true | _ -> false) p.values in
    Alcotest.(check int) "bins on" 4 (List.length on_bins)
  | _ -> Alcotest.fail "expected a periodic forcing"

(* gh#1139: a range-form periodic `on` range past the end of the period
   (365 days with 1-day steps, so the period runs 0:364) used to compile:
   wholly past, the forcing was 0 in every bin; partly past, the range was
   silently cut at the last bin. *)
let test_gh1139_periodic_on_range_wholly_past_period_rejected () =
  compile_expect_error_code ~code:"E406" ~contains:"400:500"
    (gh1135_periodic_on_model "400 'days : 500 'days")

let test_gh1139_periodic_on_range_partly_past_period_rejected () =
  (* The hint names the two-range form of the window that wraps. *)
  compile_expect_error_code ~code:"E406" ~contains:"300:364 and 0:135"
    (gh1135_periodic_on_model "300 'days : 500 'days")

let test_gh1139_periodic_on_range_ending_at_last_bin_ok () =
  (* Positive control: a range ending exactly at the last bin (364) and the
     two-range form of a window spanning the period end both compile. *)
  let m = compile_expect_ok
      (gh1135_periodic_on_model "0 'days : 7 'days, 300 'days : 364 'days") in
  match (List.hd m.time_functions).kind with
  | Ir.Periodic p ->
    Alcotest.(check int) "bin count" 365 (List.length p.values);
    let on_bins =
      List.filter (function Ir.Const 1.0 -> true | _ -> false) p.values in
    Alcotest.(check int) "bins on" (8 + 65) (List.length on_bins);
    Alcotest.(check bool) "last bin on" true
      (List.nth p.values 364 = Ir.Const 1.0)
  | _ -> Alcotest.fail "expected a periodic forcing"

(* gh#1148: `on` endpoints are model time, converted to bins by the
   forcing's `step`. With weekly bins, the range 7:13 is bin 1; the expander
   used to read the endpoints as bin indices and switch on bins 7..13 (days
   49..97). *)
let gh1148_weekly_model ?(period = "364 'days") on =
  Printf.sprintf {|
    time_unit = 'days
    compartments { S, I }
    parameters { beta : rate  N0 : count }
    forcing {
      school : periodic 'ratio {
        period = %s
        step   = 7 'days
        on     = [%s]
      }
    }
    transitions { inf : S --> I @ beta * school * S }
    init { S = N0 }
    simulate { from = 0 'days  to = 30 'days }
  |} period on

let periodic_on_bins (m : Ir.model) =
  match (List.hd m.time_functions).kind with
  | Ir.Periodic p ->
    (List.length p.values,
     List.mapi (fun i v -> (i, v)) p.values
     |> List.filter_map (fun (i, v) ->
         if v = Ir.Const 1.0 then Some i else None))
  | _ -> Alcotest.fail "expected a periodic forcing"

let test_gh1148_weekly_range_switches_on_its_bin () =
  let m = compile_expect_ok (gh1148_weekly_model "7 'days : 13 'days") in
  let (n, on) = periodic_on_bins m in
  Alcotest.(check int) "bin count" 52 n;
  Alcotest.(check (list int)) "bins on" [1] on

let test_gh1148_weekly_multi_bin_ranges () =
  (* Positive control: aligned ranges spanning several bins, including the
     first and the last bin (357:363). *)
  let m = compile_expect_ok
      (gh1148_weekly_model "0 'days : 13 'days, 28 'days : 41 'days, \
                            357 'days : 363 'days") in
  let (_, on) = periodic_on_bins m in
  Alcotest.(check (list int)) "bins on" [0; 1; 4; 5; 51] on

let test_gh1148_unitless_endpoints_are_model_time () =
  (* Bare endpoints are model time too (days here), not bin indices. *)
  let m = compile_expect_ok (gh1148_weekly_model "7:13") in
  let (_, on) = periodic_on_bins m in
  Alcotest.(check (list int)) "bins on" [1] on

let test_gh1148_misaligned_start_rejected () =
  compile_expect_error_code ~code:"E406"
    ~contains:"bins are 7 days wide, so ranges start at 0, 7, 14"
    (gh1148_weekly_model "8 'days : 13 'days")

let test_gh1148_misaligned_end_rejected () =
  compile_expect_error_code ~code:"E406" ~contains:"end at 6, 13, 20"
    (gh1148_weekly_model "7 'days : 14 'days")

let test_gh1148_past_period_bound_is_last_bin_end () =
  (* The period 364 'days holds 52 weekly bins, the last covering 357:363. *)
  compile_expect_error_code ~code:"E406" ~contains:"covers 0:363"
    (gh1148_weekly_model "357 'days : 370 'days")

let test_gh1148_past_period_bound_fractional_period () =
  (* `period = 365.25 'days, step = 1 'days` holds 365 bins, covering 0:364.
     Day 365 is past the last bin; the bound used to be ceil(period) - 1 =
     365, and the fill silently cut the range at bin 364. *)
  compile_expect_error_code ~code:"E406" ~contains:"covers 0:364"
    ({|
      time_unit = 'days
      compartments { S, I }
      parameters { beta : rate  N0 : count }
      forcing {
        school : periodic 'ratio {
          period = 365.25 'days
          step   = 1 'days
          on     = [300 'days : 365 'days]
        }
      }
      transitions { inf : S --> I @ beta * school * S }
      init { S = N0 }
      simulate { from = 0 'days  to = 30 'days }
    |})

(* I401: a range-form periodic forcing whose period is not a whole number of
   steps. The runtime divides the period into round(period / step) equal bins,
   so 365.25 days in 1-day steps is 365 bins of 1.000685 days and the bin
   edges drift off the day grid. Reported as information, not refused. *)
let test_i401_periodic_fractional_bins_noted () =
  let d = expect_diag ~severity:Diagnostics.Info ~code:"I401"
      ({|
        time_unit = 'days
        compartments { S, I }
        parameters { beta : rate  N0 : count }
        forcing {
          school : periodic 'ratio {
            period = 365.25 'days
            step   = 1 'days
            on     = [7 'days : 100 'days]
          }
        }
        transitions { inf : S --> I @ beta * school * S }
        init { S = N0 }
        simulate { from = 0 'days  to = 30 'days }
      |}) in
  if not (contains_substring ~needle:"365 bins are each 1.000685 days wide"
            d.message) then
    Alcotest.failf "I401 should state the bin width, got: %s" d.message

let test_i401_periodic_whole_bins_silent () =
  (* A period that is a whole number of steps (52 weekly bins in 364 days,
     365 daily bins in 365 days) says nothing. *)
  List.iter (fun src ->
      match compile_with_diags src with
      | Error e -> Alcotest.failf "expected compile success but got: %s" e
      | Ok d ->
        let i401 = List.filter (fun (x : Diagnostics.diagnostic) ->
            x.code = "I401") (diags_of_detail d) in
        Alcotest.(check int) "no I401" 0 (List.length i401))
    [ gh1148_weekly_model "7 'days : 13 'days";
      gh1135_periodic_on_model "7 'days : 100 'days" ]

let test_typed_time_w324_bare_numeric_simulate_warning () =
  let src = {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, I, R }
    parameters {
      beta : rate  gamma : rate  N0 : count  I0 : count
    }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0  to = 120 }
  |} in
  let d = expect_diag ~severity:Diagnostics.Warning ~code:"W324" src in
  assert_hint_contains ~needle:"'days" d

let test_typed_time_w324_unit_annotated_simulate_no_warning () =
  let src = {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, I, R }
    parameters {
      beta : rate  gamma : rate  N0 : count  I0 : count
    }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  match compile_with_diags src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok d ->
    let ds = diags_of_detail d in
    let w324 = List.filter (fun (x : Diagnostics.diagnostic) -> x.code = "W324") ds in
    Alcotest.(check int) "no W324 when unit-annotated" 0 (List.length w324)

let test_typed_time_w325_bare_numeric_at_schedule_warning () =
  (* Bare-numeric `at [50, 100]` in an intervention schedule under
     an anchored model produces W325. *)
  let src = {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, V }
    parameters {
      N0 : count
    }
    transitions {
      leak : S --> V @ 0.0 'per_day * S
    }
    interventions {
      vacc : transfer(from = S, to = V, fraction = 0.1) at [50, 100]
    }
    init { S = N0 }
    simulate { from = 0 'days  to = 120 'days }
  |} in
  let d = expect_diag ~severity:Diagnostics.Warning ~code:"W325" src in
  assert_hint_contains ~needle:"date(" d

(* gh#134: the model-side calendar nudge (W324/W325) is the symmetric
   sibling of the data-loader's W326. The cases below pin:

     - a `date(...)` literal in `simulate.from/to` (the legible form
       the warning steers toward) must not itself warn W324;
     - a `date(...)` literal in an intervention `at [...]` schedule
       must not warn W325 — date() is the suppression-by-clarity path;
     - the `events {}` block (sister construct to `interventions {}`)
       must warn W325 on a bare-numeric `at [...]` symmetrically with
       interventions;
     - an unanchored model (no `origin = date(...)`) must not warn at
       all — the nudge fires only when origin is a date. *)

let count_code ~code (d : Compiler.compile_detail) : int =
  diags_of_detail d
  |> List.filter (fun (x : Diagnostics.diagnostic) -> x.code = code)
  |> List.length

let test_gh134_date_simulate_from_to_no_w324 () =
  (* The form the W324 hint steers the author toward must be clean. *)
  let src = {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, I }
    parameters { beta : rate in [0.1, 2.0] }
    transitions { infection : S --> I @ beta * S }
    init { S = 100  I = 1 }
    simulate { from = date("2020-03-01")  to = date("2020-12-31") }
  |} in
  match compile_with_diags src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok d ->
    Alcotest.(check int) "no W324 when simulate.from/to are date()"
      0 (count_code ~code:"W324" d)

let test_gh134_date_intervention_at_no_w325 () =
  (* date() in an intervention at-schedule is the legible alternative
     the W325 hint names — it must not itself warn. *)
  let src = {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, V }
    parameters { N0 : count }
    transitions { leak : S --> V @ 0.0 'per_day * S }
    interventions {
      vacc : transfer(from = S, to = V, fraction = 0.1)
             at [date("2020-03-01"), date("2020-06-01")]
    }
    init { S = N0 }
    simulate { from = date("2020-01-01")  to = date("2020-12-31") }
  |} in
  match compile_with_diags src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok d ->
    Alcotest.(check int) "no W325 when intervention at[..] is date()"
      0 (count_code ~code:"W325" d)

let test_gh134_events_bare_numeric_at_warns_w325 () =
  (* The `events {}` block is the sister construct to `interventions {}`;
     a bare-numeric `at [...]` under a date origin must warn W325 in the
     events block too (the issue calls out "events / intervention at"). *)
  let src = {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, I }
    parameters { N0 : count }
    transitions { leak : S --> I @ 0.0 'per_day * S }
    events {
      seed : add(I, 5) at [60, 120]
    }
    init { S = N0 }
    simulate { from = date("2020-01-01")  to = date("2020-12-31") }
  |} in
  let d = expect_diag ~severity:Diagnostics.Warning ~code:"W325" src in
  assert_hint_contains ~needle:"date(" d

let test_gh134_unanchored_bare_numeric_no_nudge () =
  (* No `origin = date(...)`: bare-numeric time positions are the
     normal, intended idiom and must not warn W324/W325. The nudge is
     a date-origin-only refinement (the torsor is inactive otherwise). *)
  let src = {|
    time_unit = 'days
    compartments { S, I }
    parameters { beta : rate in [0.1, 2.0]  N0 : count }
    transitions { infection : S --> I @ beta * S }
    interventions {
      pulse : transfer(from = S, to = I, fraction = 0.1) at [50, 100]
    }
    init { S = N0  I = 1 }
    simulate { from = 730  to = 5000 }
  |} in
  match compile_with_diags src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok d ->
    Alcotest.(check int) "no W324 when unanchored" 0 (count_code ~code:"W324" d);
    Alcotest.(check int) "no W325 when unanchored" 0 (count_code ~code:"W325" d)

(* ── Typed time: calendar arithmetic ────────────────────────────────────────
   Calendar-arithmetic primitives and `date_range`. Errors and warnings
   under test:
     E327 — `add_calendar_*` / `origin` / calendar `date_range` cadence in
            an unanchored model.
     E328 — argument-shape errors (non-constant date, non-integer n).
     E329 — zero/negative cadence, count<1 in `date_range`.
     W327 — literal round-trip composition.
     W328 — `date_range` non-aligned `end`. *)

(* Helper: build a model with a single intervention `at = [...]` and
   return the resulting `Ir.AtTimes` float list. Lets us inspect the
   numeric output of `add_calendar_*` / `date_range` directly. *)
let at_times_of_first_intervention src =
  let m = compile_expect_ok src in
  Alcotest.(check int) "exactly one intervention" 1
    (List.length m.Ir.interventions);
  let iv = List.hd m.Ir.interventions in
  match iv.Ir.fire with
  | Ir.Scheduled (Ir.AtTimes ts) -> ts
  | _ -> Alcotest.failf "expected AtTimes schedule"

(* Helper: build a one-intervention `at` model that fires at one
   `add_calendar_*` result and assert the day offset. *)
let assert_at_day ~src ~expected_day =
  let ts = at_times_of_first_intervention src in
  Alcotest.(check int) "one fire time" 1 (List.length ts);
  Alcotest.(check (float 1e-9))
    "fire day equals expected" expected_day (List.hd ts)

(* ── add_calendar_months / add_calendar_years: canonical cases ──────── *)

(* Template for a one-intervention anchored model whose only firing time
   is `<expr>`. Tests substitute the expression and the expected day
   offset relative to `origin = date("2020-01-01")`. *)
let anchored_at_src ~at_expr = Printf.sprintf {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, V }
    parameters { N0 : count }
    transitions { leak : S --> V @ 0.0 'per_day * S }
    interventions {
      vacc : transfer(from = S, to = V, fraction = 0.1) at [%s]
    }
    init { S = N0 }
    simulate { from = 0 'days  to = 800 'days }
  |} at_expr

let test_phase2_add_months_leap_feb_clamp () =
  (* Jan 31 + 1 month → Feb 29 (2020 is leap).
     Day offset of Feb 29 from Jan 1, 2020 = 31 + 28 = 59. *)
  assert_at_day
    ~src:(anchored_at_src
            ~at_expr:"add_calendar_months(date(\"2020-01-31\"), 1)")
    ~expected_day:59.0

let test_phase2_add_months_non_leap_feb_clamp () =
  (* Jan 31 (2021) + 1 month → Feb 28 (2021, non-leap).
     Day offset from Jan 1, 2020 = 366 (2020 is leap) + 31 (Jan 2021)
     + 27 (Feb 1 → Feb 28) = 424. *)
  assert_at_day
    ~src:(anchored_at_src
            ~at_expr:"add_calendar_months(date(\"2021-01-31\"), 1)")
    ~expected_day:424.0

let test_phase2_add_years_leap_to_non_leap () =
  (* Feb 29, 2020 + 1 year → Feb 28, 2021 (Feb 29 clamps to Feb 28).
     Day offset = 366 + 31 + 27 = 424. *)
  assert_at_day
    ~src:(anchored_at_src
            ~at_expr:"add_calendar_years(date(\"2020-02-29\"), 1)")
    ~expected_day:424.0

let test_phase2_add_months_13_crosses_year () =
  (* Jan 31, 2020 + 13 months → Feb 28, 2021.
     Day offset from Jan 1, 2020 = 424. *)
  assert_at_day
    ~src:(anchored_at_src
            ~at_expr:"add_calendar_months(date(\"2020-01-31\"), 13)")
    ~expected_day:424.0

let test_phase2_add_months_mar_to_apr () =
  (* Mar 31, 2020 + 1 month → Apr 30, 2020 (Apr has 30 days).
     Day 0 is Jan 1, so Apr 1 is day 31 + 29 + 31 = 91 and Apr 30 is
     day 91 + 29 = 120. *)
  assert_at_day
    ~src:(anchored_at_src
            ~at_expr:"add_calendar_months(date(\"2020-03-31\"), 1)")
    ~expected_day:120.0

let test_phase2_sub_months_mar_to_feb_leap () =
  (* Mar 31, 2020 − 1 month → Feb 29, 2020 (clamp; leap year).
     Day offset = 59. *)
  assert_at_day
    ~src:(anchored_at_src
            ~at_expr:"add_calendar_months(date(\"2020-03-31\"), -1)")
    ~expected_day:59.0

let test_phase2_sub_months_mar_to_feb_non_leap () =
  (* Mar 31, 2021 − 1 month → Feb 28, 2021 (clamp; non-leap).
     Day offset from Jan 1, 2020 = 366 + 58 = 424. *)
  assert_at_day
    ~src:(anchored_at_src
            ~at_expr:"add_calendar_months(date(\"2021-03-31\"), -1)")
    ~expected_day:424.0

let test_phase2_add_months_origin_anchored () =
  (* `add_calendar_months(origin, 6)` with origin = 2020-01-01.
     Result is 2020-07-01 → day offset = 31+29+31+30+31+30 = 182. *)
  let src = {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, V }
    parameters { N0 : count }
    transitions { leak : S --> V @ 0.0 'per_day * S }
    interventions {
      vacc : transfer(from = S, to = V, fraction = 0.1)
             at [add_calendar_months(origin, 6)]
    }
    init { S = N0 }
    simulate { from = 0 'days  to = 365 'days }
  |} in
  assert_at_day ~src ~expected_day:182.0

let test_phase2_add_months_unanchored_errors () =
  (* `add_calendar_months` in an unanchored model is E327. *)
  expect_error_code
    ~code:"E327"
    ~contains:"anchored"
    {|
      time_unit = 'months
      compartments { S, V }
      parameters { N0 : count }
      transitions { leak : S --> V @ 0.0 'per_month * S }
      interventions {
        vacc : transfer(from = S, to = V, fraction = 0.1)
               at [add_calendar_months(date("2020-01-01"), 6)]
      }
      init { S = N0 }
      simulate { from = 0  to = 24 }
    |}

(* ── date_range tests ──────────────────────────────────────────────── *)

let test_phase2_date_range_affine_start_end () =
  (* date_range(2020-01-01, 2020-12-31, every = 7 'days) → 53 entries. *)
  let src = anchored_at_src
    ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2020-12-31\"), every = 7 'days)"
  in
  let m = compile_expect_ok src in
  let iv = List.hd m.Ir.interventions in
  match iv.Ir.fire with
  | Ir.Scheduled (Ir.AtTimes ts) ->
    Alcotest.(check int) "53 weekly entries" 53 (List.length ts);
    Alcotest.(check (float 1e-9)) "first entry = 0" 0.0 (List.hd ts);
    Alcotest.(check (float 1e-9)) "last entry = 364 (Dec 30)"
      364.0 (List.nth ts 52)
  | _ -> Alcotest.fail "expected AtTimes"

let test_phase2_date_range_affine_count () =
  (* date_range(2020-01-01, count = 24, every = 7 'days) → 25 entries. *)
  let src = anchored_at_src
    ~at_expr:"date_range(date(\"2020-01-01\"), count = 24, every = 7 'days)"
  in
  let m = compile_expect_ok src in
  let iv = List.hd m.Ir.interventions in
  match iv.Ir.fire with
  | Ir.Scheduled (Ir.AtTimes ts) ->
    Alcotest.(check int) "25 weekly entries (start + 24 steps)" 25
      (List.length ts);
    Alcotest.(check (float 1e-9)) "last entry = 24 * 7 = 168"
      168.0 (List.nth ts 24)
  | _ -> Alcotest.fail "expected AtTimes"

let test_phase2_date_range_calendar_months_start_end () =
  (* date_range(2020-01-01, 2024-12-01, calendar_months = 3).

     Cadence boundaries from start are Jan/Apr/Jul/Oct of each year.
     Dec 1 2024 does not land on a quarterly cadence from Jan 1 2020.
     The last entry is the latest boundary ≤ end, Oct 1 2024 (k = 19),
     so the range has 20 entries plus a W328 warning; a non-aligned `end`
     is not appended. The model below uses an `end` on the cadence
     (Oct 1 2024) for the clean start–end test; the W328 non-aligned
     case is covered separately. *)
  let src = {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, V }
    parameters { N0 : count }
    transitions { leak : S --> V @ 0.0 'per_day * S }
    interventions {
      vacc : transfer(from = S, to = V, fraction = 0.1)
             at [date_range(date("2020-01-01"), date("2024-10-01"),
                            calendar_months = 3)]
    }
    init { S = N0 }
    simulate { from = 0 'days  to = 2000 'days }
  |} in
  let m = compile_expect_ok src in
  let iv = List.hd m.Ir.interventions in
  match iv.Ir.fire with
  | Ir.Scheduled (Ir.AtTimes ts) ->
    Alcotest.(check int) "20 quarterly entries" 20 (List.length ts);
    Alcotest.(check (float 1e-9)) "first entry = 0" 0.0 (List.hd ts)
  | _ -> Alcotest.fail "expected AtTimes"

let test_phase2_date_range_calendar_years_count () =
  (* date_range(2020-01-01, count = 5, calendar_years = 1) → 6 entries:
     Jan 1 of 2020..2025. *)
  let src = {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, V }
    parameters { N0 : count }
    transitions { leak : S --> V @ 0.0 'per_day * S }
    interventions {
      vacc : transfer(from = S, to = V, fraction = 0.1)
             at [date_range(date("2020-01-01"), count = 5,
                            calendar_years = 1)]
    }
    init { S = N0 }
    simulate { from = 0 'days  to = 2500 'days }
  |} in
  let m = compile_expect_ok src in
  let iv = List.hd m.Ir.interventions in
  match iv.Ir.fire with
  | Ir.Scheduled (Ir.AtTimes ts) ->
    Alcotest.(check int) "6 annual entries (start + 5 steps)" 6
      (List.length ts);
    Alcotest.(check (float 1e-9)) "first entry = 0 (Jan 1, 2020)"
      0.0 (List.hd ts);
    (* Jan 1, 2025 = 366 (2020) + 365 (2021) + 365 (2022) + 365 (2023)
       + 366 (2024 leap) = 1827. *)
    Alcotest.(check (float 1e-9)) "last entry = 1827 (Jan 1, 2025)"
      1827.0 (List.nth ts 5)
  | _ -> Alcotest.fail "expected AtTimes"

(* gh#1068: a calendar `date_range` computes entry i from the start
   (`add_calendar_months start (i·k)`), not by stepping from the
   previous, possibly clamped, entry. From Jan 31 2020 the monthly
   entries are Jan 31, Feb 29, Mar 31, Apr 30, May 31 — stepping from
   the clamped Feb 29 would drift to Mar 29, Apr 29, May 29. *)
let month_end_expected_days = [30.0; 59.0; 90.0; 120.0; 151.0]

let check_against_add_calendar_months label ts =
  (* The oracle is the independent `add_calendar_months` expander path,
     evaluated from the start for each i. *)
  let oracle =
    List.init 5 (fun i ->
        let src = anchored_at_src
            ~at_expr:(Printf.sprintf
                        "add_calendar_months(date(\"2020-01-31\"), %d)" i) in
        match at_times_of_first_intervention src with
        | [t] -> t
        | _ -> Alcotest.failf "oracle i=%d: expected one fire time" i)
  in
  Alcotest.(check (list (float 1e-9)))
    (label ^ ": oracle is the month ends") month_end_expected_days oracle;
  Alcotest.(check (list (float 1e-9)))
    (label ^ ": equals add_calendar_months(start, i)") oracle ts

let test_gh1068_date_range_month_end_count () =
  let ts = at_times_of_first_intervention
      (anchored_at_src
         ~at_expr:"date_range(date(\"2020-01-31\"), count = 4, \
                   calendar_months = 1)") in
  check_against_add_calendar_months "count form" ts

let test_gh1068_date_range_month_end_start_end () =
  let src = anchored_at_src
      ~at_expr:"date_range(date(\"2020-01-31\"), date(\"2020-05-31\"), \
                calendar_months = 1)" in
  let ts = at_times_of_first_intervention src in
  check_against_add_calendar_months "start-end form" ts;
  (* May 31 is on cadence from Jan 31, so no W328. *)
  match compile_with_diags src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok d ->
    let w328 = List.filter (fun (x : Diagnostics.diagnostic) ->
        x.code = "W328") (diags_of_detail d) in
    Alcotest.(check int) "no W328 for an on-cadence end" 0
      (List.length w328)

let test_gh1068_date_range_leap_day_calendar_years () =
  (* The same drift on the years cadence: Feb 29 2020 stepped yearly
     clamps to Feb 28 2021; from the start, 2024's entry is Feb 29. *)
  let ts = at_times_of_first_intervention
      (anchored_at_src
         ~at_expr:"date_range(date(\"2020-02-29\"), count = 4, \
                   calendar_years = 1)") in
  let oracle =
    List.init 5 (fun i ->
        match at_times_of_first_intervention
                (anchored_at_src
                   ~at_expr:(Printf.sprintf
                               "add_calendar_years(date(\"2020-02-29\"), %d)"
                               i)) with
        | [t] -> t
        | _ -> Alcotest.failf "oracle i=%d: expected one fire time" i)
  in
  (* Jan 1 2024 is day 366+365+365+365 = 1461; Feb 29 is 59 days
     later, day 1520. *)
  Alcotest.(check (float 1e-9)) "oracle: 2024 entry is Feb 29"
    1520.0 (List.nth oracle 4);
  Alcotest.(check (list (float 1e-9)))
    "equals add_calendar_years(start, i)" oracle ts

let test_phase2_date_range_non_aligned_end_w328 () =
  (* Non-aligned end fires W328. start=Jan 1 2020, end=Jan 5 2020,
     every = 3 'days. Boundaries: Jan 1, Jan 4. Jan 5 doesn't land. *)
  let src = anchored_at_src
    ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2020-01-05\"), every = 3 'days)"
  in
  let d = expect_diag ~severity:Diagnostics.Warning ~code:"W328" src in
  assert_hint_contains ~needle:"inclusive_end" d

(* gh#1100: `inclusive_end = false` stops at the last boundary strictly
   before `end`, so an end that lands on the
   cadence is dropped. With the default `true` the same end is kept. *)
let w328_count src =
  match compile_with_diags src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok d ->
    List.length (List.filter (fun (x : Diagnostics.diagnostic) ->
        x.code = "W328") (diags_of_detail d))

let check_date_range ~label ~at_expr ~expected =
  let src = anchored_at_src ~at_expr in
  Alcotest.(check (list (float 1e-9))) label expected
    (at_times_of_first_intervention src);
  Alcotest.(check int) (label ^ ": no W328") 0 (w328_count src)

let test_gh1100_exclusive_end_fixed_day () =
  (* Jan 29 is day 28, on the weekly cadence from Jan 1. *)
  check_date_range ~label:"exclusive drops on-cadence end"
    ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2020-01-29\"), \
              every = 7 'days, inclusive_end = false)"
    ~expected:[0.0; 7.0; 14.0; 21.0];
  check_date_range ~label:"inclusive keeps on-cadence end"
    ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2020-01-29\"), \
              every = 7 'days, inclusive_end = true)"
    ~expected:[0.0; 7.0; 14.0; 21.0; 28.0];
  check_date_range ~label:"exclusive, off-cadence end unchanged"
    ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2020-01-30\"), \
              every = 7 'days, inclusive_end = false)"
    ~expected:[0.0; 7.0; 14.0; 21.0; 28.0]

let test_gh1100_exclusive_end_calendar () =
  (* May 1 is day 121, on the monthly cadence from Jan 1. *)
  check_date_range ~label:"exclusive drops on-cadence end"
    ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2020-05-01\"), \
              calendar_months = 1, inclusive_end = false)"
    ~expected:[0.0; 31.0; 60.0; 91.0];
  check_date_range ~label:"inclusive keeps on-cadence end"
    ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2020-05-01\"), \
              calendar_months = 1)"
    ~expected:[0.0; 31.0; 60.0; 91.0; 121.0];
  check_date_range ~label:"exclusive, off-cadence end unchanged"
    ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2020-05-02\"), \
              calendar_months = 1, inclusive_end = false)"
    ~expected:[0.0; 31.0; 60.0; 91.0; 121.0];
  check_date_range ~label:"exclusive, calendar_years"
    ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2022-01-01\"), \
              calendar_years = 1, inclusive_end = false)"
    ~expected:[0.0; 366.0]

let test_gh1100_exclusive_end_equal_to_start () =
  (* [start, start) is empty: `start` is itself the end, so it goes. *)
  check_date_range ~label:"fixed-day, end = start"
    ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2020-01-01\"), \
              every = 7 'days, inclusive_end = false)"
    ~expected:[];
  check_date_range ~label:"calendar, end = start"
    ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2020-01-01\"), \
              calendar_months = 1, inclusive_end = false)"
    ~expected:[]

(* gh#1093: pins `date_range` output for both cadences against a spec
   written independently of the expander's generator. Entry i of a range
   is `offset i`, measured from the start: `start + i·D` days for
   `every = D`, and `add_calendar_*(start, i·k)` for a calendar cadence
   (the oracle compiles that call, a separate expander path). On top of
   the offset: the count form yields i = 0..N; the start–end form yields
   every entry ≤ end; an end off the cadence raises W328 when
   `inclusive_end = true`, and an end on it is dropped when
   `inclusive_end = false`. The grid covers month-end and leap-day
   starts, cadences that cross month and year boundaries, a `'weeks`
   duration and a fractional `'days` duration that rounds. *)
type dr_cadence =
  | DrEvery of string * int  (* literal as written, its whole-day value *)
  | DrMonths of int
  | DrYears of int

type dr_form =
  | DrCount of int
  | DrUntil of string * bool option  (* end, `inclusive_end` if written *)

let dr_at_expr start cadence form =
  let kw = match cadence with
    | DrEvery (lit, _) -> "every = " ^ lit
    | DrMonths k -> Printf.sprintf "calendar_months = %d" k
    | DrYears k -> Printf.sprintf "calendar_years = %d" k
  in
  match form with
  | DrCount n ->
    Printf.sprintf "date_range(date(%S), count = %d, %s)" start n kw
  | DrUntil (e, inc) ->
    Printf.sprintf "date_range(date(%S), date(%S), %s%s)" start e kw
      (match inc with
       | None -> ""
       | Some b -> Printf.sprintf ", inclusive_end = %b" b)

let dr_day_of iso =
  match at_times_of_first_intervention
          (anchored_at_src ~at_expr:(Printf.sprintf "date(%S)" iso)) with
  | [t] -> t
  | _ -> Alcotest.failf "day_of %s: expected one fire time" iso

(* `offset i` for i = 0..h, from the oracle. *)
let dr_offsets start cadence h =
  match cadence with
  | DrEvery (_, d) ->
    let s = dr_day_of start in
    List.init (h + 1) (fun i -> s +. float_of_int (i * d))
  | DrMonths k | DrYears k ->
    let fn = match cadence with
      | DrMonths _ -> "add_calendar_months" | _ -> "add_calendar_years" in
    let calls = List.init (h + 1) (fun i ->
        Printf.sprintf "%s(date(%S), %d)" fn start (i * k)) in
    let ts = at_times_of_first_intervention
        (anchored_at_src ~at_expr:(String.concat ", " calls)) in
    Alcotest.(check int) "oracle length" (h + 1) (List.length ts);
    ts

let test_gh1093_date_range_pinned_grid () =
  let n_w328 = ref 0 and n_dropped = ref 0 and n_count = ref 0 in
  let check start cadence form =
    let at_expr = dr_at_expr start cadence form in
    let src = anchored_at_src ~at_expr in
    let expected, expect_w328 =
      match form with
      | DrCount n -> incr n_count; dr_offsets start cadence n, false
      | DrUntil (e, inc) ->
        let inclusive = Option.value inc ~default:true in
        let e_day = dr_day_of e in
        (* A horizon past `end` for any cadence in the grid (≥ 1 day). *)
        let h = int_of_float (e_day -. dr_day_of start) + 1 in
        let offs = dr_offsets start cadence h in
        Alcotest.(check bool) (at_expr ^ ": oracle horizon passes end")
          true (List.nth offs h > e_day);
        let kept = List.filter (fun t -> t <= e_day) offs in
        let last = List.nth kept (List.length kept - 1) in
        let aligned = last = e_day in
        if aligned && not inclusive then begin
          incr n_dropped;
          (List.filteri (fun i _ -> i < List.length kept - 1) kept, false)
        end else
          (kept, (not aligned) && inclusive)
    in
    if expect_w328 then incr n_w328;
    Alcotest.(check (list (float 1e-9))) at_expr expected
      (at_times_of_first_intervention src);
    Alcotest.(check int) (at_expr ^ ": W328 count")
      (if expect_w328 then 1 else 0) (w328_count src)
  in
  let every_cadences =
    [ DrEvery ("1 'days", 1); DrEvery ("3 'days", 3);
      DrEvery ("7 'days", 7); DrEvery ("30 'days", 30);
      DrEvery ("2 'weeks", 14); DrEvery ("1.5 'days", 2) ] in
  let every_starts = ["2020-01-01"; "2020-01-31"; "2020-02-29";
                      "2020-12-31"; "2021-02-28"] in
  List.iter (fun s ->
    List.iter (fun c ->
      List.iter (fun n -> check s c (DrCount n)) [1; 5; 40];
      List.iter (fun e ->
        List.iter (fun inc -> check s c (DrUntil (e, inc)))
          [None; Some true; Some false])
        [s; "2021-03-01"; "2021-03-03"]) every_cadences) every_starts;
  let cal_cadences = [DrMonths 1; DrMonths 3; DrMonths 13;
                      DrYears 1; DrYears 4] in
  let cal_starts = ["2020-01-01"; "2020-01-31"; "2020-02-29";
                    "2020-03-31"; "2020-08-31"; "2020-12-31"] in
  List.iter (fun s ->
    List.iter (fun c ->
      List.iter (fun n -> check s c (DrCount n)) [1; 5];
      List.iter (fun e ->
        List.iter (fun inc -> check s c (DrUntil (e, inc)))
          [None; Some false])
        [s; "2021-02-28"; "2021-12-31"; "2022-02-28"]) cal_cadences)
    cal_starts;
  (* The grid reached the branches it is meant to pin. *)
  Alcotest.(check bool) "grid reached W328" true (!n_w328 > 0);
  Alcotest.(check bool) "grid reached an exclusive on-cadence drop" true
    (!n_dropped > 0);
  Alcotest.(check bool) "grid reached the count form" true (!n_count > 0);
  (* Literal anchors, so a wrong oracle cannot pass silently: monthly
     from Jan 31 2020 lands on month ends (gh#1068), and 7-day steps
     from Feb 29 2020 cross into March on day 66. *)
  Alcotest.(check (list (float 1e-9))) "monthly from Jan 31"
    [30.0; 59.0; 90.0; 120.0]
    (at_times_of_first_intervention (anchored_at_src
       ~at_expr:(dr_at_expr "2020-01-31" (DrMonths 1) (DrCount 3))));
  Alcotest.(check (list (float 1e-9))) "weekly from Feb 29"
    [59.0; 66.0; 73.0]
    (at_times_of_first_intervention (anchored_at_src
       ~at_expr:(dr_at_expr "2020-02-29" (DrEvery ("7 'days", 7))
                   (DrCount 2))))

(* gh#1093: the affine cadence converts `start + i·D` back to a date
   with `ymd_of_days`, the closed-form inverse of `days_of_date`. Check
   it on every day from 1600-01-01 through 2600-12-31: consecutive day
   numbers map to consecutive calendar dates, and back. *)
let test_gh1093_ymd_of_days_inverts_days_of_date () =
  let n = ref 0 in
  for y = 1600 to 2600 do
    for m = 1 to 12 do
      for d = 1 to Expander.days_in_month y m do
        let dn = Expander.days_of_date y m d in
        let (y', m', d') = Expander.ymd_of_days dn in
        if (y', m', d') <> (y, m, d) then
          Alcotest.failf "ymd_of_days %d = %04d-%02d-%02d, expected \
                          %04d-%02d-%02d" dn y' m' d' y m d;
        if !n > 0 then
          Alcotest.(check int) "consecutive day numbers"
            (Expander.days_of_date 1600 1 1 + !n) dn;
        incr n
      done
    done
  done;
  Alcotest.(check bool) "covered 1001 years" true (!n > 365_000)

let test_phase2_date_range_zero_cadence_errors () =
  expect_error_code
    ~code:"E329"
    ~contains:"positive"
    (anchored_at_src
       ~at_expr:"date_range(date(\"2020-01-01\"), count = 4, every = 0 'days)")

let test_phase2_date_range_negative_calendar_cadence_errors () =
  expect_error_code
    ~code:"E329"
    ~contains:"positive"
    (anchored_at_src
       ~at_expr:"date_range(date(\"2020-01-01\"), count = 4, calendar_months = -1)")

let test_phase2_date_range_count_zero_errors () =
  expect_error_code
    ~code:"E329"
    ~contains:"≥ 1"
    (anchored_at_src
       ~at_expr:"date_range(date(\"2020-01-01\"), count = 0, every = 7 'days)")

(* gh#1118: an `end` before `start` is refused. Before the fix both
   start–end loops seeded the list with `start` unconditionally, so a
   reversed pair compiled to a single entry lying after `end`. *)
let test_gh1118_date_range_end_before_start_affine () =
  expect_error_code
    ~code:"E329"
    ~contains:"is before `start = "
    (anchored_at_src
       ~at_expr:"date_range(date(\"2020-02-01\"), date(\"2020-01-29\"), \
                 every = 7 'days)")

let test_gh1118_date_range_end_before_start_affine_exclusive () =
  expect_error_code
    ~code:"E329"
    ~contains:"is before `start = "
    (anchored_at_src
       ~at_expr:"date_range(date(\"2020-02-01\"), date(\"2020-01-29\"), \
                 every = 7 'days, inclusive_end = false)")

let test_gh1118_date_range_end_before_start_calendar () =
  expect_error_code
    ~code:"E329"
    ~contains:"is before `start = "
    (anchored_at_src
       ~at_expr:"date_range(date(\"2020-06-01\"), date(\"2020-05-01\"), \
                 calendar_months = 1, inclusive_end = false)")

let test_gh1118_date_range_end_equals_start_ok () =
  (* The boundary: `end = start` is not reversed and still yields the
     single entry `start` under the default `inclusive_end = true`. *)
  Alcotest.(check (list (float 1e-9))) "end = start gives [start]"
    [31.0]
    (at_times_of_first_intervention
       (anchored_at_src
          ~at_expr:"date_range(date(\"2020-02-01\"), date(\"2020-02-01\"), \
                    every = 7 'days)"))

let test_phase2_date_range_calendar_in_unanchored_errors () =
  expect_error_code
    ~code:"E327"
    ~contains:"anchored"
    {|
      time_unit = 'months
      compartments { S, V }
      parameters { N0 : count }
      transitions { leak : S --> V @ 0.0 'per_month * S }
      interventions {
        vacc : transfer(from = S, to = V, fraction = 0.1)
               at [date_range(date("2020-01-01"), count = 4,
                              calendar_months = 3)]
      }
      init { S = N0 }
      simulate { from = 0  to = 24 }
    |}

(* gh#1123: an unanchored `date_range` whose start is a `date(...)`
   literal and whose cadence is `every = D` compiled silently, with every
   entry at t = 0. It is E220, as for the same `date(...)` written bare;
   an `add_calendar_*` start is E327, as for that call written bare. *)
let unanchored_at_src ~at_expr =
  Printf.sprintf {|
    time_unit = 'days
    compartments { S, V }
    parameters { N0 : count }
    transitions { leak : S --> V @ 0.0 'per_day * S }
    interventions {
      vacc : transfer(from = S, to = V, fraction = 0.1) at [%s]
    }
    init { S = N0 }
    simulate { from = 0  to = 2000 }
  |} at_expr

let test_gh1123_date_range_date_start_every_count_unanchored_e220 () =
  expect_error_code
    ~code:"E220"
    ~contains:"origin"
    (unanchored_at_src
       ~at_expr:"date_range(date(\"2020-01-01\"), count = 2, every = 7 'days)")

let test_gh1123_date_range_date_start_every_end_unanchored_e220 () =
  expect_error_code
    ~code:"E220"
    ~contains:"origin"
    (unanchored_at_src
       ~at_expr:"date_range(date(\"2020-01-01\"), date(\"2020-01-15\"), \
                 every = 7 'days)")

let test_gh1123_date_range_add_calendar_start_unanchored_e327 () =
  expect_error_code
    ~code:"E327"
    ~contains:"anchored"
    (unanchored_at_src
       ~at_expr:"date_range(add_calendar_months(date(\"2020-01-01\"), 1), \
                 count = 2, every = 7 'days)")

(* ── Round-trip W327 ───────────────────────────────────────────────── *)

let test_phase2_round_trip_w327 () =
  (* `add_calendar_months(add_calendar_months(date("2020-01-31"), 1), -1)`
     fires W327. *)
  let src = anchored_at_src
    ~at_expr:"add_calendar_months(add_calendar_months(date(\"2020-01-31\"), 1), -1)"
  in
  let d = expect_diag ~severity:Diagnostics.Warning ~code:"W327" src in
  assert_hint_contains ~needle:"non-invertible" d

(* ── origin tests ──────────────────────────────────────────────────── *)

let test_phase2_origin_in_simulate_from_anchored () =
  (* `simulate { from = origin }` in anchored mode resolves to 0.0. *)
  let m = compile_expect_ok {|
    time_unit = 'days
    origin = date("2020-01-01")
    compartments { S, I, R }
    parameters {
      beta : rate  gamma : rate  N0 : count  I0 : count
    }
    let N = S + I + R
    transitions {
      infection : S --> I @ beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = origin  to = 120 'days }
  |} in
  Alcotest.(check (float 1e-9))
    "simulate.t_start = 0 (origin)"
    0.0 m.Ir.simulation.Ir.t_start

let test_phase2_origin_in_unanchored_errors () =
  (* `origin` reference in unanchored mode is E327. *)
  expect_error_code
    ~code:"E327"
    ~contains:"unanchored"
    {|
      time_unit = 'months
      compartments { S, V }
      parameters { N0 : count }
      transitions { leak : S --> V @ 0.0 'per_month * S }
      interventions {
        vacc : transfer(from = S, to = V, fraction = 0.1) at [origin]
      }
      init { S = N0 }
      simulate { from = 0  to = 24 }
    |}

(* ── #161: dt as a model knob in the simulate block ───────────────────── *)

let dt_model_body = {|
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  N0 : count  I0 : count }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
|}

let test_simulate_dt_plain () =
  (* `simulate { dt = 0.5 }` lowers to simulation.dt = Some 0.5. *)
  let src = dt_model_body ^ {|
    simulate { from = 0 'days  to = 100 'days  dt = 0.5 }
  |} in
  match Compiler.compile ~name:"test_sim_dt_plain" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (match m.Ir.simulation.Ir.dt with
     | Some d -> Alcotest.(check (float 1e-9)) "simulation.dt = 0.5" 0.5 d
     | None   -> Alcotest.fail "expected simulation.dt = Some 0.5, got None")

let test_simulate_dt_omitted_is_none () =
  (* No dt in the simulate block → simulation.dt = None (CLI default applies). *)
  let src = dt_model_body ^ {|
    simulate { from = 0 'days  to = 100 'days }
  |} in
  match Compiler.compile ~name:"test_sim_dt_none" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (match m.Ir.simulation.Ir.dt with
     | None   -> ()
     | Some d -> Alcotest.failf "expected simulation.dt = None, got Some %g" d)

let test_simulate_dt_unit_aware () =
  (* dt is unit-aware like from/to: `dt = 0.05 'months` is one month-scaled
     step. The model time unit is days (default). The 'months factor is the
     Gregorian mean month, days_per(Months) = 365.2425 / 12 = 30.436875 days
     (expander.ml `days_per`), so 0.05 months = 0.05 * 30.436875 =
     1.52184375 days. *)
  let src = {|
    time_unit = 'days
  |} ^ dt_model_body ^ {|
    simulate { from = 0 'days  to = 100 'days  dt = 0.05 'months }
  |} in
  match Compiler.compile ~name:"test_sim_dt_unit" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok m ->
    (match m.Ir.simulation.Ir.dt with
     | Some d ->
       let expected = 0.05 *. (365.2425 /. 12.0) in  (* = 1.52184375 *)
       Alcotest.(check (float 1e-9)) "dt = 0.05 'months in days" expected d
     | None -> Alcotest.fail "expected simulation.dt = Some _, got None")

let test_simulate_unknown_key_errors () =
  (* A typo'd / unsupported simulate key is a clear error, never silently
     dropped (no-loose-semantics). *)
  compile_expect_error_code ~code:"E106" ~contains:"step"
    (dt_model_body ^ {|
    simulate { from = 0 'days  to = 100 'days  step = 0.5 }
  |})

(* Like [compile_expect_error_code] but asserts several substrings are all
   present in the diagnostic payload (code + directional message + block name). *)
let compile_expect_error_all ~code ~contains src =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"sep_err" src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.failf "expected error %s but compile succeeded" code
  | Error e ->
    if not (contains_substring ~needle:code e) then
      Alcotest.failf "expected error code %s, got: %s" code e;
    List.iter (fun n ->
      if not (contains_substring ~needle:n e) then
        Alcotest.failf "expected error to contain %S, got: %s" n e) contains

(* ── Directional block-separator diagnostics (gh#414) ───────────────────────
   A stray comma between members of a whitespace block, or a missing comma
   between `compartments` members, is a directional E001 naming the block and
   the fix, not a bare `E001 syntax error`. These assert the directional
   message fires; a bare E001 contains neither "separates members with
   whitespace" nor "comma-separated". *)
let sep_model_compartments = "compartments { S, I, R }\n"
let sep_model_rest = {|
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = 999  I = 1 }
  |}

let test_sep_comma_in_parameters () =
  compile_expect_error_all ~code:"E001"
    ~contains:["separates members with whitespace"; "parameters"]
    (sep_model_compartments
     ^ "parameters { beta : rate, gamma : rate }\n"
     ^ sep_model_rest)

let test_sep_comma_in_transitions () =
  compile_expect_error_all ~code:"E001"
    ~contains:["separates members with whitespace"; "transitions"]
    (sep_model_compartments
     ^ "parameters { beta : rate  gamma : rate }\n"
     ^ {|
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N,
      recovery  : I --> R  @ gamma * I
    }
    init { S = 999  I = 1 }
  |})

let test_sep_comma_in_dimensions () =
  compile_expect_error_all ~code:"E001"
    ~contains:["separates members with whitespace"; "dimensions"]
    ({|
    dimensions { age = [young, old], region = [north, south] }
    |}
     ^ sep_model_compartments
     ^ "parameters { beta : rate  gamma : rate }\n"
     ^ sep_model_rest)

let test_sep_missing_comma_in_compartments () =
  compile_expect_error_all ~code:"E001"
    ~contains:["comma-separated"; "compartments"]
    ("compartments { S I R }\n"
     ^ "parameters { beta : rate  gamma : rate }\n"
     ^ sep_model_rest)

(* Positive control: the canonical separators (comma-separated compartments,
   whitespace-separated parameters/transitions) still compile with no error. *)
let test_sep_canonical_separators_compile () =
  let src =
    sep_model_compartments
    ^ "parameters { beta : rate  gamma : rate }\n"
    ^ sep_model_rest in
  match Compiler.compile ~name:"sep_ok" src with
  | Ok _ -> ()
  | Error e -> Alcotest.failf "canonical separators should compile, got: %s" e

(* ── Forcing unknown-kwarg rejection (gh#423) ────────────────────────────────
   A typo in a forcing kwarg — `value_column = ...` for `value_col` — was
   dropped and the selector fell back to its default. It is an E409 naming the
   unknown key. *)
let forcing_kwarg_model extra_kw = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate }
    forcing {
      cov : interpolated 'ratio {
        times = [0, 100, 200]
        values = [1.0, 1.5, 1.2]
|} ^ extra_kw ^ {|
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * cov(t) * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = 999  I = 1 }
  |}

let test_forcing_unknown_kwarg_e409 () =
  compile_expect_error_all ~code:"E409"
    ~contains:["value_column"; "cov"]
    (forcing_kwarg_model "        value_column = 3\n")

let test_forcing_known_kwargs_ok () =
  (* The same model with only recognized kwargs (times/values) compiles — the
     unknown-kwarg check does not reject valid arguments. *)
  match Compiler.compile ~name:"forcing_ok" (forcing_kwarg_model "") with
  | Ok _ -> ()
  | Error e -> Alcotest.failf "forcing with only known kwargs should compile, got: %s" e

(* ── gh#423: typed forcing arg values (FStr | FExpr) ──────────────────────────
   A quoted string in a forcing kwarg names the outside world (a data file or a
   file column); a bare word names something inside the model (a param, a table,
   a dimension) or a closed enum. Consumers require the arm matching each
   kwarg's role, so `value_col = C` (bare) → E410, `method = "linear"` (quoted)
   → E411, `method = banana` → E411; the happy paths (`method = linear`, quoted
   selectors) compile. Proposal: docs/dev/proposals/2026-07-10-dsl-surface-consistency.md §1.2. *)
let gh423_inline_forcing extra = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate }
    forcing {
      cov : interpolated 'ratio {
        times = [0, 100, 200]
        values = [1.0, 1.5, 1.2]
|} ^ extra ^ {|
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * cov(t) * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = 999  I = 1 }
  |}

let test_forcing_method_bare_linear_ok () =
  match Compiler.compile ~name:"m_ok" (gh423_inline_forcing "        method = linear\n") with
  | Ok _ -> ()
  | Error e -> Alcotest.failf "bare `method = linear` should compile, got: %s" e

let test_forcing_method_quoted_e411 () =
  compile_expect_error_code ~code:"E411" ~contains:"bare enum"
    (gh423_inline_forcing "        method = \"linear\"\n")

let test_forcing_method_unknown_e411 () =
  compile_expect_error_code ~code:"E411" ~contains:"banana"
    (gh423_inline_forcing "        method = banana\n")

(* ── bspline forcing kind (proposal 2026-10-27-estimable-bsplines §4.3, §4.4) ──
   A clamped B-spline over a window, held outside it. Two knot forms, exactly
   one given; `link = identity | log`. The runtime evaluates it
   (rust/crates/sim); these pin what the compiler emits and refuses. *)
let bspline_model ?(params = "") ?(kind = "bspline") body = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { gamma : rate %s }
    forcing {
      beta_t : %s %s
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta_t * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = 999  I = 1 }
  |} params kind body

let bspline_kind (m : Ir.model) =
  match (List.hd m.time_functions).kind with
  | Ir.BSpline b -> b
  | _ -> Alcotest.fail "expected a bspline forcing"

let test_bspline_uniform_compiles () =
  let b = bspline_kind (compile_expect_ok (bspline_model {|'per_day {
        window  = [0 'days, 80 'days]
        n_basis = 6
        coefs   = [0.3, 0.4, 0.5, 0.3, 0.2, 0.25]
      }|})) in
  (match b.knots with
   | Ir.Knots_uniform { n_intervals; _ } ->
     Alcotest.(check int) "n_basis - degree intervals" 3 n_intervals
   | Ir.Knots_explicit _ -> Alcotest.fail "window form must be uniform knots");
  Alcotest.(check int) "default degree" 3 b.degree;
  Alcotest.(check bool) "default link identity" true (b.link = Ir.Link_identity);
  (match b.coefs with
   | Ir.Coefs_explicit cs -> Alcotest.(check int) "coefs" 6 (List.length cs)
   | Ir.Coefs_smooth _ -> Alcotest.fail "explicit coefs expected")

let test_bspline_explicit_compiles () =
  let b = bspline_kind (compile_expect_ok (bspline_model {|'per_day {
        breakpoints = [0 'days, 10 'days, 30 'days, 80 'days]
        degree      = 2
        coefs       = [0.3, 0.4, 0.5, 0.3, 0.2]
      }|})) in
  (match b.knots with
   | Ir.Knots_explicit bps -> Alcotest.(check int) "breakpoints" 4 (List.length bps)
   | Ir.Knots_uniform _ -> Alcotest.fail "breakpoints form must be explicit knots");
  Alcotest.(check int) "degree" 2 b.degree

(* A window end read from an observation anchor stays one `obs_anchor` node,
   which the runtime substitutes per data vintage. *)
let test_bspline_anchored_window () =
  let b = bspline_kind (compile_expect_ok (bspline_model {|'per_day {
        window  = [0 'days, last_obs - 2 'weeks]
        n_basis = 4
        coefs   = [0.3, 0.4, 0.5, 0.3]
      }|})) in
  match b.knots with
  | Ir.Knots_uniform { upper = Ir.ObsAnchor _; _ } -> ()
  | _ -> Alcotest.fail "the window end must compile to an obs_anchor node"

(* §4.4: under `link = log` the unit scale s enters each coefficient as + ln s,
   so the value is s·exp(g). `'per_week` under `time_unit = 'days` is s = 1/7. *)
let test_bspline_log_link_shifts_coefficients () =
  let b = bspline_kind (compile_expect_ok (bspline_model {|'per_week {
        window  = [0 'days, 12 'weeks]
        n_basis = 4
        link    = log
        coefs   = [0.7, 1.0, 1.2, 0.5]
      }|})) in
  Alcotest.(check bool) "link log" true (b.link = Ir.Link_log);
  match b.coefs with
  | Ir.Coefs_explicit (Ir.BinOp { op = Ir.Add; left = Ir.Const 0.7;
                                  right = Ir.Const ls } :: _) ->
    Alcotest.(check (float 1e-15)) "ln(1/7)" (Float.log (1.0 /. 7.0)) ls
  | _ -> Alcotest.fail "a log-link coefficient must be c + ln s"

let test_bspline_both_knot_forms_e408 () =
  compile_expect_error_code ~code:"E408" ~contains:"not both"
    (bspline_model {|'per_day {
        window = [0 'days, 80 'days]
        breakpoints = [0 'days, 80 'days]
        n_basis = 4
        coefs = [0.3, 0.4, 0.5, 0.3]
      }|})

let test_bspline_no_knots_e408 () =
  compile_expect_error_code ~code:"E408" ~contains:"missing its knots"
    (bspline_model {|'per_day { n_basis = 4  coefs = [0.3, 0.4, 0.5, 0.3] }|})

let test_bspline_window_shape_e408 () =
  compile_expect_error_code ~code:"E408" ~contains:"`window` has 3 entries"
    (bspline_model {|'per_day {
        window = [0 'days, 40 'days, 80 'days]
        n_basis = 4
        coefs = [0.3, 0.4, 0.5, 0.3]
      }|})

let test_bspline_n_basis_with_breakpoints_e408 () =
  compile_expect_error_code ~code:"E408" ~contains:"implied by `breakpoints`"
    (bspline_model {|'per_day {
        breakpoints = [0 'days, 40 'days, 80 'days]
        n_basis = 5
        coefs = [0.3, 0.4, 0.5, 0.3, 0.2]
      }|})

let test_bspline_coef_count_e408 () =
  compile_expect_error_code ~code:"E408" ~contains:"knots give 6 basis functions"
    (bspline_model {|'per_day {
        window = [0 'days, 80 'days]
        n_basis = 6
        coefs = [0.3, 0.4, 0.5, 0.3]
      }|})

let test_bspline_n_basis_not_above_degree_e408 () =
  compile_expect_error_code ~code:"E408" ~contains:"n_basis (3) must be greater than degree (3)"
    (bspline_model {|'per_day {
        window = [0 'days, 80 'days]
        n_basis = 3
        coefs = [0.3, 0.4, 0.5]
      }|})

let test_spline_degree_above_five_e408 () =
  compile_expect_error_code ~code:"E408" ~contains:"degree (6) must be at most 5"
    (bspline_model {|'per_day {
        window = [0 'days, 80 'days]
        n_basis = 9
        degree = 6
        coefs = [1, 1, 1, 1, 1, 1, 1, 1, 1]
      }|});
  compile_expect_error_code ~code:"E408" ~contains:"degree (6) must be at most 5"
    (bspline_model ~kind:"periodic_spline" {|'per_day {
        period = 7 'days
        n_basis = 9
        degree = 6
        coefs = [1, 1, 1, 1, 1, 1, 1, 1, 1]
      }|})

let test_bspline_unknown_key_e409 () =
  compile_expect_error_code ~code:"E409" ~contains:"has no argument 'knots'"
    (bspline_model {|'per_day {
        window = [0 'days, 80 'days]
        n_basis = 4
        knots = 3
        coefs = [0.3, 0.4, 0.5, 0.3]
      }|})

let test_spline_unknown_link_e411 () =
  compile_expect_error_code ~code:"E411" ~contains:"unknown link 'logit'"
    (bspline_model {|'per_day {
        window = [0 'days, 80 'days]
        n_basis = 4
        link = logit
        coefs = [0.3, 0.4, 0.5, 0.3]
      }|})

(* Proposal §5.2: ∂f/∂θ = h′ · Σ_j (∂c_j/∂θ) · B_j, each basis
   function a `forcing_basis` node. Pinned on the emitted, simplified IR. *)
let bspline_tf ?(link = Ir.Link_identity) ?(knots = Ir.Knots_uniform
    { lower = Ir.Const 0.0; upper = Ir.Const 80.0; n_intervals = 1 }) coefs : Ir.time_function =
  { name = "f"; kind = Ir.BSpline { knots; degree = 3; coefs = Ir.Coefs_explicit coefs; link };
    dim = (0, 0); lag = None; data_source = None }

let grad_of tf param =
  match Autodiff.differentiate_rate (Ir.TimeFunc "f") [ param ] [ tf ] [] with
  | Error msg -> Alcotest.failf "∂f/∂%s must be emitted, got: %s" param msg
  | Ok grads -> (match List.assoc_opt param grads with
      | Some (Ir.DEGrad e) -> e
      | _ -> Alcotest.failf "∂f/∂%s: expected a DEGrad" param)

let fb k = Ir.ForcingBasis { forcing = "f"; index = k; space = Ir.Space_spline }

let test_spline_coef_gradient_is_its_basis () =
  let c = [ Ir.Const 0.3; Ir.Param "c2"; Ir.Const 0.5; Ir.Const 0.3 ] in
  Alcotest.(check bool) "identity: ∂f/∂c2 = B_1" true (grad_of (bspline_tf c) "c2" = fb 1);
  Alcotest.(check bool) "log: ∂f/∂c2 = f · B_1" true
    (grad_of (bspline_tf ~link:Ir.Link_log c) "c2"
     = Ir.BinOp { op = Ir.Mul; left = Ir.TimeFunc "f"; right = fb 1 });
  let ps : Ir.time_function =
    { name = "f"; kind = Ir.PeriodicSpline { period = Ir.Const 7.0; n_basis = 4; degree = 3; coefs = c;
                                             link = Ir.Link_identity };
      dim = (0, 0); lag = None; data_source = None } in
  Alcotest.(check bool) "periodic_spline: ∂f/∂c2 = B_1" true (grad_of ps "c2" = fb 1)

(* A coefficient that is arithmetic over the parameter gets the chain rule:
   c = [a, 2a, 0, -a] gives ∂f/∂a = B_0 + 2 B_1 - B_3, with no B_2 term. *)
let test_spline_coef_gradient_chain_rule () =
  let a = Ir.Param "a" in
  let c = [ a; Ir.BinOp { op = Ir.Mul; left = Ir.Const 2.0; right = a }; Ir.Const 0.0;
            Ir.UnOp { op = Ir.Neg; arg = a } ] in
  let g = grad_of (bspline_tf c) "a" in
  let rec indices = function
    | Ir.ForcingBasis { index; _ } -> [ index ]
    | Ir.BinOp b -> indices b.left @ indices b.right
    | Ir.UnOp u -> indices u.arg
    | Ir.Reduce ts -> List.concat_map indices ts
    | _ -> []
  in
  Alcotest.(check (list int)) "bases of the coefficients that read a" [ 0; 1; 3 ]
    (List.sort compare (indices g))

(* The knots, window and period place the basis: still E600. *)
let test_spline_structural_parameter_still_e600 () =
  let window = bspline_tf ~knots:(Ir.Knots_uniform
      { lower = Ir.Const 0.0; upper = Ir.Param "t1"; n_intervals = 1 })
      [ Ir.Const 0.3; Ir.Const 0.4; Ir.Const 0.5; Ir.Const 0.3 ] in
  (match Autodiff.differentiate_rate (Ir.TimeFunc "f") [ "t1" ] [ window ] [] with
   | Ok _ -> Alcotest.fail "a parameter in a window end must be refused"
   | Error msg ->
     Alcotest.(check bool) "names the window" true
       (contains_substring ~needle:"window or breakpoints" msg && contains_substring ~needle:"t1" msg));
  let ps : Ir.time_function =
    { name = "f"; kind = Ir.PeriodicSpline { period = Ir.Param "p"; n_basis = 4; degree = 3;
        coefs = [ Ir.Const 1.0; Ir.Const 1.0; Ir.Const 1.0; Ir.Const 1.0 ]; link = Ir.Link_identity };
      dim = (0, 0); lag = None; data_source = None } in
  match Autodiff.differentiate_rate (Ir.TimeFunc "f") [ "p" ] [ ps ] [] with
  | Ok _ -> Alcotest.fail "a parameter in a period must be refused"
  | Error msg -> Alcotest.(check bool) "names the period" true (contains_substring ~needle:"the period" msg)

(* A whole model: the coefficient parameter compiles, and its rate gradient
   carries the basis node. *)
let test_bspline_param_coef_compiles_with_gradient () =
  let m = compile_expect_ok (bspline_model ~params:"c2 : rate in [0.01, 1.0]" {|'per_day {
        window = [0 'days, 80 'days]
        n_basis = 4
        coefs = [0.3, c2, 0.5, 0.3]
      }|}) in
  let tr = List.find (fun (t : Ir.transition) -> t.name = "infection") m.transitions in
  match List.assoc_opt "c2" tr.rate_grad with
  | Some (Ir.DEGrad g) ->
    let s = Yojson.Safe.to_string (Serde.expr_to_json g) in
    Alcotest.(check bool) "rate_grad reads forcing_basis(beta_t, 1)" true
      (contains_substring ~needle:{|{"forcing_basis":{"name":"beta_t","index":1}}|} s)
  | _ -> Alcotest.fail "c2 must carry a rate gradient"

(* `Compiler.compile` stops before the dimension checker that `camdlc` runs,
   so this calls it on the compiled model. A unit-literal coefficient is
   dimensioned without being a parameter (a parameter would stop at E600). *)
let test_bspline_log_link_dimensioned_coef_e301 () =
  let dimcheck_codes kind link =
    let m = compile_expect_ok (bspline_model ~kind (Printf.sprintf {|'per_day {
        %s
        n_basis = 4
        link = %s
        coefs = [-1.0, 0.2 'per_day, -1.0, -1.0]
      }|} (if kind = "bspline" then "window = [0 'days, 80 'days]" else "period = 7 'days") link)) in
    List.filter_map (fun (d : Dimcheck.diagnostic) ->
        if d.severity = Dimcheck.Error then Some (d.code, d.message) else None)
      (Dimcheck.check_model m).diagnostics
  in
  List.iter (fun kind ->
    (match dimcheck_codes kind "log" with
     | [ ("E301", msg) ] when contains_substring ~needle:"coefficient 2 must be dimensionless" msg -> ()
     | ds -> Alcotest.failf "%s, link = log: expected one E301, got [%s]" kind
               (String.concat "; " (List.map fst ds)));
    (* Identity link: coefficients carry the forcing's unit. *)
    Alcotest.(check (list string)) (kind ^ ", link = identity: no dimension error") []
      (List.map fst (dimcheck_codes kind "identity")))
    [ "bspline"; "periodic_spline" ]

(* ── smooth coefficient form (proposal 2026-10-27-estimable-bsplines §6.4) ── *)
let smooth_model ?(params = "") ?(modes = "z[mode] : real dim 1 ~ normal(mu = 0.0, sigma = 1.0)")
    ?(kind = "bspline") ?(knots = "window = [0 'days, 168 'days]\n        n_basis = 12")
    ?(extra = "link = log") ?(smooth = "smooth(level = a_b, slope = b_b, scale = tau_b, modes = z, per = 1 'weeks)") () =
  Printf.sprintf {|
    time_unit = 'days
    dimensions { mode = [m1, m2, m3, m4, m5, m6, m7, m8, m9, m10] }
    compartments { S, I, R }
    parameters {
      gamma : rate in [0.01, 1.0]
      a_b   : real dim 1 ~ normal(mu = -1.9, sigma = 0.6)
      b_b   : real dim 1/T ~ normal(mu = 0.0, sigma = 0.005)
      tau_b : positive dim 1 ~ exponential(rate = 5.99)
      %s
      %s
    }
    forcing {
      log_beta : %s 'per_day {
        %s
        %s
        coefs = %s
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I @ log_beta * S * I / N
      recovery  : I --> R @ gamma * I
    }
    init { S = 999  I = 1 }
  |} modes params kind knots extra smooth

let test_smooth_compiles () =
  let m = compile_expect_ok (smooth_model ()) in
  match (List.hd m.time_functions).kind with
  | Ir.BSpline { coefs = Ir.Coefs_smooth { modes; per; level; _ }; link = Ir.Link_log; _ } ->
    Alcotest.(check int) "n_basis - 2 modes" 10 (List.length modes);
    Alcotest.(check bool) "modes are the family's cells in order" true
      (List.hd modes = Ir.Param "z_m1" && List.nth modes 9 = Ir.Param "z_m10");
    Alcotest.(check bool) "level is the parameter (unit scale 1)" true (level = Ir.Param "a_b");
    (match per with
     | Ir.UnitLiteral { value = 7.0; _ } -> ()
     | _ -> Alcotest.fail "per = 1 'weeks is 7 days")
  | _ -> Alcotest.fail "expected a log-link bspline with smooth coefs"

let test_smooth_gradient_spaces () =
  let m = compile_expect_ok (smooth_model ()) in
  let tr = List.find (fun (t : Ir.transition) -> t.name = "infection") m.transitions in
  let json p = match List.assoc_opt p tr.rate_grad with
    | Some (Ir.DEGrad g) -> Yojson.Safe.to_string (Serde.expr_to_json g)
    | _ -> Alcotest.failf "%s carries no gradient" p
  in
  Alcotest.(check bool) "slope reads the linear basis" true
    (contains_substring ~needle:{|"space":"linear"|} (json "b_b"));
  Alcotest.(check bool) "a mode reads its whitened basis" true
    (contains_substring ~needle:{|{"forcing_basis":{"name":"log_beta","index":4,"space":"whitened"}}|} (json "z_m5"));
  Alcotest.(check bool) "the scale reads every whitened basis" true
    (contains_substring ~needle:{|"index":9,"space":"whitened"|} (json "tau_b"));
  Alcotest.(check bool) "the level reads no basis" false (contains_substring ~needle:"forcing_basis" (json "a_b"))

let test_smooth_refusals () =
  compile_expect_error_code ~code:"E413" ~contains:"accepted only as the coefs of a bspline"
    (smooth_model ~kind:"periodic_spline" ~knots:"period = 365 'days\n        n_basis = 12" ());
  compile_expect_error_code ~code:"E413" ~contains:"needs degree at least 2"
    (smooth_model ~extra:"link = log\n        degree = 1" ~knots:"window = [0 'days, 168 'days]\n        n_basis = 12" ());
  compile_expect_error_code ~code:"E413" ~contains:"has 10 cells but 14 basis functions"
    (smooth_model ~knots:"window = [0 'days, 168 'days]\n        n_basis = 14" ());
  compile_expect_error_code ~code:"E413" ~contains:"must name an indexed parameter family"
    (smooth_model ~smooth:"smooth(level = a_b, slope = b_b, scale = tau_b, modes = a_b, per = 1 'weeks)" ());
  compile_expect_error_code ~code:"E413" ~contains:"is missing 'per'"
    (smooth_model ~smooth:"smooth(level = a_b, slope = b_b, scale = tau_b, modes = z)" ());
  compile_expect_error_code ~code:"E413" ~contains:"has no argument 'tau'"
    (smooth_model ~smooth:"smooth(level = a_b, slope = b_b, scale = tau_b, modes = z, per = 1 'weeks, tau = 1)" ());
  compile_expect_error_code ~code:"E414" ~contains:"prior exactly normal(mu = 0.0, sigma = 1.0)"
    (smooth_model ~modes:"z[mode] : real dim 1 ~ normal(mu = 0.0, sigma = 2.0)" ());
  compile_expect_error_code ~code:"E414" ~contains:"must be declared `real`"
    (smooth_model ~modes:"z[mode] : positive dim 1 in [0, 8] ~ normal(mu = 0.0, sigma = 1.0)" ())

(* A parameter in `per` sets kappa and is structural. *)
let test_smooth_param_per_is_e600 () =
  compile_expect_error_code ~code:"E600" ~contains:"reference duration `per`"
    (smooth_model ~params:"tref : duration in [1 'days, 30 'days]"
       ~smooth:"smooth(level = a_b, slope = b_b, scale = tau_b, modes = z, per = tref)" ())

let test_smooth_dimensions_e301 () =
  let errs src =
    let m = compile_expect_ok src in
    List.filter_map (fun (d : Dimcheck.diagnostic) ->
        if d.severity = Dimcheck.Error then Some d.message else None)
      (Dimcheck.check_model m).diagnostics
  in
  Alcotest.(check (list string)) "the stated dimensions pass" [] (errs (smooth_model ()));
  let bad = errs (smooth_model ~smooth:"smooth(level = a_b, slope = a_b, scale = tau_b, modes = z, per = 1 'weeks)" ()) in
  Alcotest.(check bool) "a dimensionless slope is E301" true
    (List.exists (contains_substring ~needle:"smooth `slope` must have dimension") bad);
  let bad = errs (smooth_model ~smooth:"smooth(level = a_b, slope = b_b, scale = tau_b, modes = z, per = 1.0)" ()) in
  Alcotest.(check bool) "a dimensionless per is E301" true
    (List.exists (contains_substring ~needle:"smooth `per` must have dimension") bad);
  let bad = errs (smooth_model ~smooth:"smooth(level = b_b, slope = b_b, scale = tau_b, modes = z, per = 1 'weeks)" ()) in
  Alcotest.(check bool) "a level per unit time is E301" true
    (List.exists (contains_substring ~needle:"smooth `level` must be dimensionless") bad);
  let bad = errs (smooth_model ~smooth:"smooth(level = a_b, slope = b_b, scale = b_b, modes = z, per = 1 'weeks)" ()) in
  Alcotest.(check bool) "a scale per unit time is E301" true
    (List.exists (contains_substring ~needle:"smooth `scale` must be dimensionless") bad)

(* An indexed let-family reference in `projected` (`projected = m[v]` with
   `let m[v in village] = …`) must resolve as a derived expression, not fall
   through to transition incidence and E507. This is symmetric to a bare let
   reference and independent of the likelihood family: a count and a
   proportion family must both compile the identical projection. *)
let projection_indexed_let ~lik =
  Printf.sprintf {|
time_unit = 'days
compartments { S, I }
dimensions { village = [va, vb] }
stratify(by = village)
parameters { beta : rate in [0,1]  mm : count in [0,1000] }
transitions { inf[v in village] : S[v] --> I[v] @ beta * S[v] }
let m[v in village] = mm
observations {
  catch[v in village] {
    columns { time : time, village : dim, y : count }
    projected = m[v]
    %s
  }
}
init { S[va] = 100  S[vb] = 100  I[va] = 1  I[vb] = 1 }
simulate { from = 0 'days  to = 5 'days }
|} lik

let test_projection_indexed_let_count_ok () =
  match Compiler.compile ~name:"f36_count"
    (projection_indexed_let ~lik:"y ~ neg_binomial(mean = projected, r = 1.0)") with
  | Ok _ -> ()
  | Error e -> Alcotest.failf "indexed-let projection (count) should compile, got: %s" e

let test_projection_indexed_let_prop_ok () =
  match Compiler.compile ~name:"f36_prop"
    (projection_indexed_let ~lik:"y ~ binomial(n = 100, p = projected)") with
  | Ok _ -> ()
  | Error e -> Alcotest.failf "indexed-let projection (proportion) should compile, got: %s" e

(* A file-backed forcing whose time_col/value_col literals are spliced in, so a
   bare (unquoted) selector can be contrasted with the quoted form. Writes its
   data file to a temp dir the model's `data =` path resolves against. *)
let gh423_file_forcing ~time_col ~value_col =
  let dir = Filename.get_temp_dir_name () in
  let tsv = Filename.concat dir "camdl_gh423_cov.tsv" in
  let oc  = open_out tsv in
  output_string oc "t\tforce\n0\t1.0\n100\t1.5\n200\t1.2\n";
  close_out oc;
  let src = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate }
    forcing {
      cov : interpolated 'ratio {
        data      = "camdl_gh423_cov.tsv"
        time_col  = %s
        value_col = %s
        method    = linear
      }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * cov(t) * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = 999  I = 1 }
  |} time_col value_col in
  Compiler.compile ~name:"gh423f" ~filename:(Filename.concat dir "m.camdl") src

let test_forcing_selector_quoted_ok () =
  match gh423_file_forcing ~time_col:"\"t\"" ~value_col:"\"force\"" with
  | Ok _    -> ()
  | Error e -> Alcotest.failf "quoted file-column selectors should compile, got: %s" e

let test_forcing_selector_bare_e410 () =
  Diagnostics.json_errors_mode := true;
  let r = gh423_file_forcing ~time_col:"\"t\"" ~value_col:"force" in
  Diagnostics.json_errors_mode := false;
  match r with
  | Ok _    -> Alcotest.failf "a bare `value_col = force` selector should be rejected (E410)"
  | Error e ->
    if not (contains_substring ~needle:"E410" e) then
      Alcotest.failf "expected E410, got: %s" e;
    if not (contains_substring ~needle:"quoted column name" e) then
      Alcotest.failf "E410 must name the quote fix, got: %s" e

(* ── gh#423: a recurring window ends at `to`, and `until` is refused ─────────
   The recurring window end is spelled `to` (matching `set`
   blocks and `simulate { from … to … }`). `until` is rejected with a migration
   diagnostic (E113) that names the rewrite, not a bare E001. *)
let gh423_sched_model end_kw = Printf.sprintf {|
    time_unit = 'days
    compartments { S, V, I, R }
    parameters { beta : rate  gamma : rate }
    interventions {
      vacc : transfer(fraction = 0.1, from = S, to = V) { every = 30 'days  from = 0 'days  %s = 90 'days }
    }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = 999  I = 1 }
    simulate { from = 0 'days  to = 365 'days }
  |} end_kw

let test_schedule_to_recurring_ok () =
  match Compiler.compile ~name:"sched_to" (gh423_sched_model "to") with
  | Ok _    -> ()
  | Error e -> Alcotest.failf "`to = ` recurring window end should compile, got: %s" e

let test_schedule_until_migration_e113 () =
  compile_expect_error_code ~code:"E113" ~contains:"until"
    (gh423_sched_model "until")

(* ── An unknown unit literal is E102 ─────────────────────────────────────────
   The lexer lexes a general `'<name>` into UNIT_IDENT, so a typo'd unit like
   `'per_capita` reaches the parser's `unit_lit` rule and fires E102 with its
   "expected one of …" list. A lexer that produced UNIT_IDENT only for the
   known literals would leave E102 unreachable and report the typo as a raw
   `unexpected character '''` lex error. *)
let test_unknown_unit_literal_e102 () =
  compile_expect_error_code ~code:"E102" ~contains:"per_capita"
    {|
    compartments { S, I, R }
    parameters { beta : positive 'per_capita  gamma : rate }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ gamma * I
    }
    init { S = 999  I = 1 }
  |}

(* A known unit literal lexes through the same general rule and is accepted by
   `unit_lit`: a model using `'per_day` compiles without an E102. *)
let test_known_unit_literal_still_ok () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate }
    let N = S + I + R
    transitions {
      infection : S --> I  @ beta * S * I / N
      recovery  : I --> R  @ 0.1 'per_day * I
    }
    init { S = 999  I = 1 }
  |} in
  match Compiler.compile ~name:"known_unit" src with
  | Ok _ -> ()
  | Error e -> Alcotest.failf "model with 'per_day should compile, got: %s" e

(* ── gh#464: top-level `time_unit` must be a duration unit ───────────────────
   The parser accepts any unit literal here. A rate/count/ratio unit has no day
   mapping, so the model compiled clean until some path happened to call
   `days_per` and surfaced an `Invalid_argument` as a bare E001.            ── *)

let time_unit_model u = Printf.sprintf {|
    time_unit = '%s
    compartments { S }
    parameters { x : rate }
    transitions {}
    init { S = 100 }
    simulate { from = 0 to = 10 }
  |} u

let test_time_unit_rate_rejected () =
  compile_expect_error_code ~code:"E228" ~contains:"per_day" (time_unit_model "per_day")

let test_time_unit_count_rejected () =
  compile_expect_error_code ~code:"E228" ~contains:"count" (time_unit_model "count")

let test_time_unit_ratio_rejected () =
  compile_expect_error_code ~code:"E228" ~contains:"ratio" (time_unit_model "ratio")

let test_time_unit_durations_still_compile () =
  (* Positive control: every duration unit must remain accepted. *)
  List.iter (fun u ->
    match Compiler.compile ~name:"tu_ok" (time_unit_model u) with
    | Ok _ -> ()
    | Error e -> Alcotest.failf "time_unit = '%s should compile, got: %s" u e
  ) ["days"; "weeks"; "months"; "years"]

let test_time_unit_bad_reported_before_e001 () =
  (* The defect: a duration literal under a non-time time_unit reached
     `days_per` and surfaced as
     E001 Invalid_argument("days_per: non-time unit has no time scale").
     The located E228 must fire instead, and no E001 may follow. *)
  let src = {|
    time_unit = 'count
    compartments { S, I }
    parameters { tau : duration }
    transitions { rec : I --> S @ I / 5 'days }
    init { S = 100  I = 1 }
    simulate { from = 0 to = 10 }
  |} in
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"tu_e001" src in
  Diagnostics.json_errors_mode := false;
  (match result with
   | Ok _ -> Alcotest.fail "expected E228 but compile succeeded"
   | Error e ->
     Alcotest.(check bool) "E228 present" true  (contains_substring ~needle:"E228" e);
     Alcotest.(check bool) "no E001 fallout" false (contains_substring ~needle:"E001" e))

(* ── gh#181: structured, non-raising compile_outcome ─────────────────────────
   compile_outcome returns every diagnostic as a value and never raises; on a
   post-expansion error (Validate's E507) both surfaces return it as a value:
   [compile] as [Error], [compile_outcome] as [value = None]. The two SEIR
   models differ by one character: the observation projects
   `incidence(infection)` (a real transition) or `incidence(infektion)` (a
   typo). A bare unknown name in `incidence(...)` falls through expansion to a
   dangling CumulativeFlow, which `ocaml/lib/ir/validate.ml` reports as E507. A
   name used in a rate or likelihood would be caught earlier as a front-end
   E100, so the dangling projection is the route that exercises the late
   path. *)

let outcome_model_ok = {|
    time_unit = 'days
    compartments { S, E, I, R }
    let N = S + E + I + R
    parameters {
      beta  : rate        in [0.001, 0.5]
      sigma : rate        in [0.01,  1.0]
      gamma : rate        in [0.01,  1.0]
      rho   : probability in [0.0,   1.0]
      k     : real        in [0.1,  100.0]
    }
    transitions {
      infection   : S --> E  @ beta * S * I / N
      progression : E --> I  @ sigma * E
      recovery    : I --> R  @ gamma * I
    }
    observations {
      weekly_cases {
        columns       { time : time, weekly_cases : count }
        covers        = closing_at(time, 7 'days)
        projected  = incidence(infection)
        emit_schedule = every 7 'days
        weekly_cases ~ neg_binomial(mean = rho * projected, r = k)
      }
    }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |}

let outcome_model_late_err = {|
    time_unit = 'days
    compartments { S, E, I, R }
    let N = S + E + I + R
    parameters {
      beta  : rate        in [0.001, 0.5]
      sigma : rate        in [0.01,  1.0]
      gamma : rate        in [0.01,  1.0]
      rho   : probability in [0.0,   1.0]
      k     : real        in [0.1,  100.0]
    }
    transitions {
      infection   : S --> E  @ beta * S * I / N
      progression : E --> I  @ sigma * E
      recovery    : I --> R  @ gamma * I
    }
    observations {
      weekly_cases {
        columns       { time : time, weekly_cases : count }
        covers        = closing_at(time, 7 'days)
        projected  = incidence(infektion)
        emit_schedule = every 7 'days
        weekly_cases ~ neg_binomial(mean = rho * projected, r = k)
      }
    }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |}

let test_compile_outcome_clean_returns_value () =
  let o = Compiler.compile_outcome ~name:"oc_clean" outcome_model_ok in
  (match o.Compiler.value with
   | Some _ -> ()
   | None   -> Alcotest.failf "clean model: expected Some value, got None");
  let n_err =
    List.length
      (List.filter
         (fun (d : Diagnostics.diagnostic) -> d.severity = Diagnostics.Error)
         o.Compiler.diagnostics)
  in
  Alcotest.(check int) "clean model: no Error-severity diagnostics" 0 n_err

let test_compile_outcome_late_error_is_value_not_raise () =
  (* A post-expansion error (Validate's E507) must arrive as a value from both
     surfaces: [compile] returns [Error] rather than raising Compile_error, so
     the CLI exits 1 cleanly instead of on an uncaught exception, and
     [compile_outcome] returns [value = None]. json mode keeps the rendered
     payload a compact JSON array we can grep for the code. *)
  Diagnostics.json_errors_mode := true;
  let compile_result = Compiler.compile ~name:"oc_err" outcome_model_late_err in
  Diagnostics.json_errors_mode := false;
  (match compile_result with
   | Ok _ ->
     Alcotest.failf "expected compile to return Error on a dangling \
                     observation reference, got Ok"
   | Error payload ->
     if not (contains_substring ~needle:"E507" payload) then
       Alcotest.failf "compile Error payload should name E507, got: %s" payload);
  (* compile_outcome surfaces the same error as a value. *)
  let o = Compiler.compile_outcome ~name:"oc_err" outcome_model_late_err in
  Alcotest.(check bool) "compile_outcome: value is None on error"
    true (o.Compiler.value = None);
  Alcotest.(check bool) "compile_outcome: E507 surfaced as a value"
    true (count_diags_with_code o.Compiler.diagnostics "E507" >= 1)

(* gh#181: decl-keyed post-expansion (validate) errors carry the source loc of
   the offending declaration, not no_loc. *)
let test_validate_decl_error_has_location () =
  let src = {|
    compartments { S, I, X : real }
    parameters { beta : rate in [0, 1] }
    transitions { infection : S --> I @ beta * S * I }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let diags = Compiler.collect_diagnostics ~name:"loc_e509" src in
  match List.find_opt (fun (d : Diagnostics.diagnostic) -> d.code = "E509") diags with
  | None -> Alcotest.failf "expected E509 (real compartment with no ODE)"
  | Some d ->
    Alcotest.(check bool) "E509 carries a real source location (line > 0)"
      true (d.loc.Diagnostics.line > 0)

(* gh#181: a reference error (E507, dangling observation transition) points at
   its enclosing observation rather than no_loc. *)
let test_validate_reference_error_has_location () =
  let src = {|
    compartments { S, I, R }
    parameters { beta : rate in [0,1]  gamma : rate in [0,1]  rho : probability in [0,1] }
    transitions {
      infection : S --> I @ beta * S * I
      recovery  : I --> R @ gamma * I
    }
    observations {
      cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 1 'days)
        projected  = incidence(recoveryX)
        emit_schedule = every 1 'days
        cases ~ poisson(rate = rho * projected)
      }
    }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let diags = Compiler.collect_diagnostics ~name:"loc_e507" src in
  match List.find_opt (fun (d : Diagnostics.diagnostic) -> d.code = "E507") diags with
  | None -> Alcotest.failf "expected E507 (dangling observation transition)"
  | Some d ->
    Alcotest.(check bool) "E507 points at the enclosing observation (line > 0)"
      true (d.loc.Diagnostics.line > 0)

(* gh#181: dimcheck (dimensional) errors point at the offending construct.
   dimcheck is disabled globally for compiler tests, so enable it here. *)
let test_dimcheck_error_has_location () =
  let src = {|
    compartments { S, I }
    parameters { beta : rate in [0, 1] }
    transitions { infection : S --> I @ beta + S }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let prev = !Compiler.no_dim_check in
  Compiler.no_dim_check := false;
  let diags = Compiler.collect_diagnostics ~name:"loc_e300" src in
  Compiler.no_dim_check := prev;
  match List.find_opt (fun (d : Diagnostics.diagnostic) -> d.code = "E300") diags with
  | None -> Alcotest.failf "expected E300 (dimensional error)"
  | Some d ->
    Alcotest.(check bool) "E300 points at the transition (line > 0)"
      true (d.loc.Diagnostics.line > 0)

(* gh#181: lint L402 (dead compartment) points at the compartment. *)
let test_lint_warning_has_location () =
  let src = {|
    compartments { S, I, Z }
    parameters { beta : rate in [0, 1] }
    transitions { infection : S --> I @ beta * S * I }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let diags = Compiler.collect_diagnostics ~name:"loc_l402" src in
  match List.find_opt (fun (d : Diagnostics.diagnostic) -> d.code = "L402") diags with
  | None -> Alcotest.failf "expected L402 (dead compartment)"
  | Some d ->
    Alcotest.(check bool) "L402 points at the compartment (line > 0)"
      true (d.loc.Diagnostics.line > 0)

(* gh#453: a `simulate` horizon that is not a forward interval. `camdlc check`
   accepted `from > to` and `from == to`; only the Rust IR loader
   (`InvalidHorizon`) refused it, after compilation had reported success.
   The reversed-dates case is the likely real-world one. *)
let horizon_src ?(origin = "") ~from_ ~to_ () = Printf.sprintf {|
time_unit = 'days
%s
compartments { S, I }
parameters { beta : rate in [0,1] }
transitions { infection : S --> I @ beta * S * I / (S + I) }
init { S = 99 I = 1 }
simulate { from = %s to = %s }
|} origin from_ to_

let test_gh453_reversed_horizon_is_e602 () =
  compile_expect_error_code ~code:"E602" ~contains:"from = 100"
    (horizon_src ~from_:"100 'days" ~to_:"10 'days" ())

let test_gh453_empty_horizon_is_e602 () =
  compile_expect_error_code ~code:"E602" ~contains:"to = 10"
    (horizon_src ~from_:"10 'days" ~to_:"10 'days" ())

let test_gh453_reversed_dates_is_e602 () =
  compile_expect_error_code ~code:"E602" ~contains:"swapped"
    (horizon_src ~origin:{|origin = date("2020-01-01")|}
       ~from_:{|date("2020-06-01")|} ~to_:{|date("2020-03-01")|} ())

let test_gh453_forward_horizons_compile () =
  List.iter (fun src ->
    match Compiler.compile ~name:"gh453_ok" src with
    | Ok _ -> ()
    | Error e -> Alcotest.failf "a forward horizon must compile: %s" e)
    [ horizon_src ~from_:"0 'days" ~to_:"10 'days" ();
      horizon_src ~origin:{|origin = date("2020-01-01")|}
        ~from_:{|date("2020-03-01")|} ~to_:{|date("2020-06-01")|} ();
      horizon_src ~origin:{|origin = date("2020-01-01")|}
        ~from_:"origin" ~to_:"add_calendar_years(origin, 2)" () ]

(* gh#501 / gh#674: a transition's or stream's loc must start at its name.
   Every `transition_decl` / `obs_decl` production begins with nullable
   nonterminals (`doc_opt`, `lineage_attr_opt`); with both empty, menhir's bare
   `$startpos` is the end of the previous token, so the caret landed on the
   previous declaration (or on `transitions {` / `observations {`). *)
let loc_of_first ~code ~name src =
  match List.find_opt (fun (d : Diagnostics.diagnostic) -> d.code = code)
          (Compiler.collect_diagnostics ~name src) with
  | None -> Alcotest.failf "expected %s" code
  | Some d -> (d.loc.Diagnostics.line, d.loc.Diagnostics.col)

let test_gh501_transition_diagnostic_on_its_own_line () =
  (* The issue's reproduction: E225 is about `progress`, on line 7 here. *)
  let src = {|
time_unit = 'days
compartments { S, E, I }
parameters { beta : rate in [0,2]  gamma : rate in [0,1] }
transitions {
  infection : S --> E @ beta * S * I
  progress : E --> I via hyper_erlang(branch(label = a, stages = 2, mean = 3.0, weight = 1.5))
  recovery : I --> S @ gamma * I
}
init { S = 99 I = 1 }
simulate { from = 0 'days to = 10 'days }
|} in
  Alcotest.(check (pair int int)) "E225 carets `progress` (line 7, col 3)"
    (7, 3) (loc_of_first ~code:"E225" ~name:"gh501_e225" src)

let test_gh674_dimcheck_diagnostic_on_its_own_line () =
  let src = {|
time_unit = 'days
compartments { S, I, R }
parameters { beta : rate in [0,1]  gamma : rate in [0,1] }
transitions {
  infection : S --> I @ beta * S * I / (S + I + R)
  recovery  : I --> R @ gamma + I
}
init { S = 99 I = 1 }
simulate { from = 0 'days to = 10 'days }
|} in
  let prev = !Compiler.no_dim_check in
  Compiler.no_dim_check := false;
  let got = loc_of_first ~code:"E300" ~name:"gh674_e300" src in
  Compiler.no_dim_check := prev;
  Alcotest.(check (pair int int)) "E300 carets `recovery` (line 7, col 3)"
    (7, 3) got

let test_gh501_observation_diagnostic_on_its_own_line () =
  (* The observation twin: E350 (no `covers`) is about `deaths`, line 16. *)
  let src = {|
time_unit = 'days
compartments { S, I, R }
parameters { beta : rate in [0,1]  gamma : rate in [0,1] }
transitions {
  infection : S --> I @ beta * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
observations {
  cases {
    columns   { time : time, cases : count }
    covers    = day(time)
    projected = incidence(infection)
    cases ~ poisson(rate = projected)
  }
  deaths {
    columns   { time : time, deaths : count }
    projected = incidence(recovery)
    deaths ~ poisson(rate = projected)
  }
}
init { S = 99 I = 1 }
simulate { from = 0 'days to = 10 'days }
|} in
  Alcotest.(check (pair int int)) "E350 carets `deaths` (line 16, col 3)"
    (16, 3) (loc_of_first ~code:"E350" ~name:"gh501_e350" src)

(* gh#453: E602 is located at the `to = ...` entry (line 8, col 29 below). *)
let test_gh453_horizon_error_is_located_at_to () =
  Alcotest.(check (pair int int)) "E602 carets `to = ...`"
    (8, 29)
    (loc_of_first ~code:"E602" ~name:"gh453_loc"
       (horizon_src ~from_:"100 'days" ~to_:"10 'days" ()))

(* ── gh#112: table-lookup arity validation ──────────────────────────────────
   A table declared `C_age : age × age` (rank 2) must be indexed with exactly
   two indices. The defect: under-indexing (`C_age[a]`) fell through a loop
   over the user's index items rather than the declared table dimensions,
   which terminated short and produced a partial-prefix linear index, a
   silently wrong cell; over-indexing read the declared dimensions out of
   range. Both must be E202. *)

let arity_model ~lookup = Printf.sprintf {|
time_unit = 'days
compartments { S, E, I, R }
dimensions { age = [child, adult] }
stratify(by = age)
let N_local[a in age] = S[a] + E[a] + I[a] + R[a]
parameters { beta : rate in [0.001, 0.5] }
tables { C_age[a: age, b: age] : positive = [[12.0, 4.0], [4.0, 8.0]] }
transitions {
  infection[a in age] : S[a] --> E[a]
    @ beta * S[a] * sum(b in age, %s * I[b] / N_local[b])
  recovery[a in age]  : I[a] --> R[a] @ 0.1 * I[a]
}
init { S[child] = 100  I[child] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} lookup

let test_table_lookup_under_indexed_e202 () =
  (* C_age is rank 2; supplying one index must error, not silently
     resolve a prefix cell. *)
  compile_expect_error_code ~code:"E202" ~contains:"C_age"
    (arity_model ~lookup:"C_age[a]")

let test_table_lookup_over_indexed_e202 () =
  (* C_age is rank 2; supplying three indices must error. *)
  compile_expect_error_code ~code:"E202" ~contains:"C_age"
    (arity_model ~lookup:"C_age[a, b, a]")

let test_table_lookup_correct_arity_ok () =
  (* The two-index form still compiles (guard must not over-fire). *)
  let _ = compile_expect_ok (arity_model ~lookup:"C_age[a, b]") in
  ()

(* ── E287: partial dimension omission in a rate read ─────────────────────────
   A compartment stratified over 2+ dimensions (E has [age, latent_stage])
   referenced in a rate with *some but not all* dimensions dropped (`E[a]`) has
   no defined cell. Falling through to name-mangling (`E_adult`) would raise
   E100 against a synthetic compartment the user never wrote, with no source
   loc and a name they cannot act on. It must be a located E287 that names the
   real compartment and points at the explicit-marginalization fix.

   Guarded alongside: bare name `E` (sums all dims), full index `E[a, s]`,
   explicit `sum(s in latent_stage, E[a, s])`, and the single-dim FOI contact
   pattern `sum(b in age, C[a,b]*I[b]/N[b])`, none of which may trip the
   guard. *)

(* `rate` is spliced into the recovery transition's rate body; `E` has
   [age, latent_stage], `I`/`S`/`R` have [age]. *)
let partial_omit_model ~rate = Printf.sprintf {|
time_unit = 'days
compartments { S, E, I, R }
dimensions {
  age = [child, adult]
  latent_stage = [e1, e2]
}
stratify(by = age)
stratify(by = latent_stage, only = [E])
parameters {
  beta : rate in [0.001, 0.5]
  sigma : rate in [0.01, 1.0]
  gamma : rate in [0.01, 1.0]
}
transitions {
  infection[a in age] : S[a] --> E[a, e1] @ beta * S[a] * I[a]
  progression[a in age] : E[a, e1] --> E[a, e2] @ sigma * E[a, e1]
  onset[a in age] : E[a, e2] --> I[a] @ sigma * E[a, e2]
  recovery[a in age] : I[a] --> R[a] @ %s
}
init { S[child] = 100  I[child] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} rate

let test_partial_dimension_omission_e287_with_loc () =
  (* `E[a]` must give a located E287 naming the real compartment 'E', not
     E100 'undeclared name E_adult' with no source loc. *)
  let src = partial_omit_model ~rate:"gamma * E[a]" in
  let diags = Compiler.collect_diagnostics ~name:"partial_omit" src in
  (match List.find_opt (fun (d : Diagnostics.diagnostic) -> d.code = "E100") diags with
   | Some _ -> Alcotest.failf "partial index must NOT fall through to E100 (synthetic name)"
   | None -> ());
  match List.find_opt (fun (d : Diagnostics.diagnostic) -> d.code = "E287") diags with
  | None -> Alcotest.failf "expected E287 for partial dimension omission E[a]"
  | Some d ->
    (* the diagnostic must carry a real source location, not no_loc *)
    Alcotest.(check bool) "E287 points at the index node (line > 0)"
      true (d.loc.Diagnostics.line > 0);
    (* and name the real compartment + its dimensions *)
    Alcotest.(check bool) "E287 names compartment 'E'"
      true (contains_substring ~needle:"'E'" d.message);
    Alcotest.(check bool) "E287 lists the dimensions"
      true (contains_substring ~needle:"latent_stage" d.message)

let test_bare_name_sums_all_dims_ok () =
  (* Omitting all dimensions (bare `E`) sums over them (the PopSum path) and
     must not trip the partial-index guard. *)
  let _ = compile_expect_ok (partial_omit_model ~rate:"gamma * I[a] * E") in
  ()

let test_full_index_resolves_ok () =
  (* Fully-indexed `E[a, e1]` resolves to the concrete cell. *)
  let _ = compile_expect_ok (partial_omit_model ~rate:"gamma * E[a, e1]") in
  ()

let test_explicit_marginalization_sum_ok () =
  (* The blessed marginalization form `sum(s in latent_stage, E[a, s])`. *)
  let _ = compile_expect_ok
    (partial_omit_model ~rate:"gamma * sum(s in latent_stage, E[a, s])") in
  ()

(* The single-dimension FOI contact pattern: I is [age] (one dim), so the
   indexed reads C[a,b] (table), I[b], N[b] are all full — no partial omission.
   Must compile (the guard must not misfire on single-dim compartments). *)
let foi_model = {|
time_unit = 'days
compartments { S, I, R }
dimensions {
  age = [child, adult]
}
stratify(by = age)
let N[a in age] = S[a] + I[a] + R[a]
parameters {
  beta : rate in [0.001, 0.5]
  gamma : rate in [0.01, 1.0]
}
tables { C[a: age, b: age] : positive = [[12.0, 4.0], [4.0, 8.0]] }
transitions {
  infection[a in age] : S[a] --> I[a]
    @ beta * S[a] * sum(b in age, C[a, b] * I[b] / N[b])
  recovery[a in age] : I[a] --> R[a] @ gamma * I[a]
}
init { S[child] = 100  I[child] = 1 }
simulate { from = 0 'days  to = 10 'days }
|}

let test_single_dim_foi_pattern_ok () =
  let _ = compile_expect_ok foi_model in
  ()

(* ── gh#117: duplicate / cross-namespace declaration names ───────────────────
   build_lookup_tables used Hashtbl.replace (silent last-wins). A duplicate
   within a namespace, or the same name in two namespaces (e.g. a parameter and
   a let both named `N`), must be a hard error naming both declarations — not a
   silent resolution to whichever the lookup order happens to favour. *)

let test_duplicate_parameter_rejected () =
  compile_expect_error_code ~code:"E278" ~contains:"beta" {|
    compartments { S, I }
    parameters {
      beta : rate in [0, 1]
      beta : rate in [0, 1]
    }
    transitions { inf : S --> I @ beta * S * I }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |}

let test_duplicate_let_rejected () =
  compile_expect_error_code ~code:"E278" ~contains:"k" {|
    compartments { S, I }
    parameters { beta : rate in [0, 1] }
    let k = 1.0
    let k = 2.0
    transitions { inf : S --> I @ beta * k * S * I }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |}

let test_cross_namespace_param_and_let_rejected () =
  (* `N` declared as both a parameter and a let: expressions would resolve to
     one of them depending on lookup order — must be a hard ambiguity error. *)
  compile_expect_error_code ~code:"E278" ~contains:"N" {|
    compartments { S, I }
    parameters {
      beta : rate in [0, 1]
      N    : count in [1, 1e9]
    }
    let N = S + I
    transitions { inf : S --> I @ beta * S * I / N }
    init { S = 100  I = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |}

let test_cross_namespace_expanded_name_rejected () =
  (* The collision is on expanded names. The bases differ (`I_a` the
     compartment, `I` the indexed parameter), so a check on base names alone
     passes, but `I[grp]` expands to `I_a`, `I_b`, and `I_a` collides with the
     literal compartment `I_a`. The check must catch the expanded collision. *)
  compile_expect_error_code ~code:"E278" ~contains:"I_a" {|
    compartments { S, I_a }
    dimensions { grp = [a, b] }
    parameters {
      beta  : rate in [0, 1]
      I[grp] : count in [0, 1000]
    }
    transitions { inf : S --> I_a @ beta * S * I_a }
    init { S = 100  I_a = 1 }
    simulate { from = 0 'days  to = 10 'days }
  |}

(* ── gh#114: stratified initial conditions vs expanded compartments ──────────
   `init { S = N0 }` where S is stratified into S_child/S_adult must be
   rejected (the bare key S is not a real expanded compartment). An init for a
   compartment that does not exist at all must also be rejected. A concrete
   cell (`S[child]`) is accepted. The bare stratified key gives one located
   diagnostic (E277), not a no-location E513 followed by a located E277. *)

let init_strat_model ~init = Printf.sprintf {|
time_unit = 'days
compartments { S, E, I, R }
dimensions { age = [child, adult] }
stratify(by = age)
parameters { beta : rate in [0.001, 0.5] }
transitions {
  infection[a in age] : S[a] --> E[a] @ beta * S[a] * I[a]
  recovery[a in age]  : I[a] --> R[a] @ 0.1 * I[a]
}
init { %s }
simulate { from = 0 'days  to = 10 'days }
|} init

let test_init_bare_stratified_rejected () =
  compile_expect_error_code ~code:"E277" ~contains:"S"
    (init_strat_model ~init:"S = 5000\n  I[child] = 10")

let test_init_unknown_compartment_rejected () =
  compile_expect_error_code ~code:"E277" ~contains:"X_child"
    (init_strat_model ~init:"X[child] = 5000\n  I[child] = 10")

let test_init_concrete_cell_ok () =
  let _ = compile_expect_ok
    (init_strat_model ~init:"S[child] = 4990\n  S[adult] = 5000\n  I[child] = 10") in
  ()

let test_init_bare_stratified_single_diagnostic () =
  (* Exactly one diagnostic for the one root cause. *)
  let src = init_strat_model ~init:"S = 5000\n  I[child] = 10" in
  let diags = Compiler.collect_diagnostics ~name:"init_one_diag" src in
  let errs = List.filter (fun (d : Diagnostics.diagnostic) ->
    d.severity = Diagnostics.Error
    && contains_substring ~needle:"S" d.message
    && not (contains_substring ~needle:"undeclared" d.message)) diags in
  Alcotest.(check int) "exactly one init-membership diagnostic for `S`"
    1 (List.length errs);
  (match errs with
   | [d] -> Alcotest.(check string) "located E277" "E277" d.code
   | _ -> ())

(* An init entry naming a level of a dimension whose levels could not be read
   (its data file is missing): the expander's membership check built its hint
   from the dimension's cells, which are none, and raised [Failure "hd"]. The
   compile reported that as a no-location `E001: hd`, in place of the missing
   file. The missing file is the root cause and is what is reported. *)
let test_init_on_unread_dimension_reports_the_file () =
  let src = {|
time_unit = 'days
compartments { S, I }
dimensions { patch = read("data/missing-for-init-test.tsv", column = "patch") }
stratify(by = patch)
parameters { gamma : rate in [0.01, 1.0] }
transitions {
  recovery[p in patch] : I[p] --> S[p] @ gamma * I[p]
}
init { I[north] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  let diags = Compiler.collect_diagnostics ~name:"init_unread_dim" src in
  let codes = List.map (fun (d : Diagnostics.diagnostic) -> d.code) diags in
  Alcotest.(check bool) "no E001 (no exception escaped)" false (List.mem "E001" codes);
  Alcotest.(check bool) "the missing file is reported (E200)" true (List.mem "E200" codes)

(* gh#1228, the same crash at an intervention's or event's `add`/`set` target:
   the target-membership check built its hint with `List.hd` of the
   compartment's cells, which are none when the dimension's file is missing. *)
let test_action_target_on_unread_dimension_reports_the_file () =
  let model block = Printf.sprintf {|
time_unit = 'days
compartments { S, I }
dimensions { patch = read("data/missing-for-action-test.tsv", column = "patch") }
stratify(by = patch)
parameters { gamma : rate in [0.01, 1.0] }
transitions {
  recovery[p in patch] : I[p] --> S[p] @ gamma * I[p]
}
%s
simulate { from = 0 'days  to = 10 'days }
|} block in
  List.iter (fun (what, block) ->
    let diags = Compiler.collect_diagnostics ~name:"action_unread_dim" (model block) in
    let codes = List.map (fun (d : Diagnostics.diagnostic) -> d.code) diags in
    Alcotest.(check bool) (what ^ ": no E001 (no exception escaped)") false
      (List.mem "E001" codes);
    Alcotest.(check bool) (what ^ ": the missing file is reported (E200)") true
      (List.mem "E200" codes))
    [ ("intervention add", "interventions { seed : add(I[north], 1) at [1] }");
      ("event set", "events { zap : { I[north] = 0  at = [1] } }") ]

(* ── gh#733: an init entry may read another compartment's initial value ──────
   The entries are evaluated in dependency order against the partially built
   state, so `S = N0 - I` reads the `I` that was just seeded. Two things follow
   and are pinned here:

   1. A reference cycle has no evaluation order — every candidate reads a
      compartment that has not been built yet — and is rejected as E515 naming
      the whole loop.
   2. The ODE forward-sensitivity seed `ic_grad` must differentiate the value
      the runtime computes, which means each entry closed over the ones it
      reads. `init { A = A0   B = A0 - A }` starts B at 0, so ∂B/∂A0 = 0;
      differentiating the raw `A0 - A`, where `Pop` is a zero leaf, would
      report 1, a silently wrong gradient on a model that compiles. *)

let init_dep_model ~init = Printf.sprintf {|
time_unit = 'days
compartments { A, B }
parameters { A0 : count in [1, 1000]  mu : rate in [0, 1] }
transitions { decay : A --> B @ mu * A }
init { %s }
simulate { from = 0 'days  to = 10 'days }
|} init

let test_init_dependency_cycle_rejected () =
  compile_expect_error_code ~code:"E515" ~contains:"A -> B -> A"
    (init_dep_model ~init:"A = B + 1\n  B = A - 1")

let test_init_dependency_cycle_hint_says_chain_not_loop () =
  compile_expect_error_code ~code:"E515" ~contains:"a chain, not a loop"
    (init_dep_model ~init:"A = B + 1\n  B = A - 1")

(* gh#1222: the expander builds the IR's sections in a fixed order, and the
   order is part of the output: a `let` first read by a section is hoisted
   into the IR's bindings when that section is expanded. Here `obs_scale` is
   first read by an observation and `cull_frac` by an intervention, so their
   order in [bindings] is the order the two sections ran in: observations
   before interventions. Pinned so a change to that order is a visible
   decision, not a side effect. *)
let test_hoisted_binding_order_follows_section_order () =
  let m = compile_expect_ok {|
time_unit = 'days
compartments { S, E, I, R }
dimensions { age = [child, adult] }
stratify(by = age)
let N_local[a in age] = S[a] + E[a] + I[a] + R[a]
let obs_scale[a in age] = S[a] / (S[a] + I[a] + R[a])
let cull_frac[a in age] = I[a] / (I[a] + S[a] + R[a])
parameters {
  beta  : rate in [0.001, 0.5]
  sigma : rate in [0.01, 1.0]
  gamma : rate in [0.01, 1.0]
  rho   : probability in [0.0, 1.0]
  k     : real        in [0.1, 100.0]
}
transitions {
  infection[a in age] : S[a] --> E[a] @ beta * S[a] * sum(b in age, I[b] / N_local[b])
  progression[a in age] : E[a] --> I[a]  @ sigma * E[a]
  recovery[a in age]    : I[a] --> R[a]  @ gamma * I[a]
}
observations {
  weekly_cases {
    columns       { time : time, weekly_cases : count }
    covers        = closing_at(time, 7 'days)
    projected     = sum(a in age, incidence(infection[a]))
    emit_schedule = every 7 'days
    weekly_cases  ~ neg_binomial(mean = rho * projected * obs_scale[child], r = k)
  }
}
interventions {
  cull : transfer(fraction = cull_frac[adult], from = I[adult], to = R[adult]) at [20]
}
init { S[child] = 4990  S[adult] = 5000  I[child] = 10 }
simulate { from = 0 'days  to = 100 'days }
|} in
  Alcotest.(check (list string)) "hoisted bindings, in IR order"
    [ "N_local_child"; "N_local_adult"; "obs_scale_child"; "cull_frac_adult" ]
    (List.map (fun (b : Ir.binding) -> b.bname) m.Ir.bindings)

(* gh#1219: [Init_order.closed] substitutes a binding's body for every
   [BindingRef]. A cycle among bindings has no closed form; the expander never
   emits one (it reports a `let` cycle itself), so this is an IR built by
   hand or by a drifted expander, and it must fail with the cycle named rather
   than recurse until the stack overflows. A binding read twice without a
   cycle (a diamond) is not one. *)
let test_init_closed_binding_cycle_is_named () =
  let b name e : Ir.binding = { bname = name; bexpr = e } in
  let ic = [ ("A", Ir.Deterministic (Ir.BindingRef "a")) ] in
  let bindings = [ b "a" (Ir.BindingRef "b"); b "b" (Ir.BindingRef "a") ] in
  (* The unguarded substitution is a tail call, so it spins rather than
     overflowing: bound it, as the gh#492 cases do. *)
  let prev = Sys.signal Sys.sigalrm
      (Sys.Signal_handle (fun _ -> raise Compile_timed_out)) in
  let restore () = ignore (Unix.alarm 0); Sys.set_signal Sys.sigalrm prev in
  (match ignore (Unix.alarm 5); Init_order.closed ic ~bindings with
   | _ -> restore (); Alcotest.fail "a binding cycle closed to an expression"
   | exception Failure msg ->
     restore ();
     Alcotest.(check bool) ("names the cycle: " ^ msg) true
       (contains_substring ~needle:"a -> b -> a" msg)
   | exception Compile_timed_out -> restore (); Alcotest.fail "closed did not terminate on a binding cycle"
   | exception Stack_overflow -> restore (); Alcotest.fail "stack overflow on a binding cycle");
  let add l r = Ir.BinOp { op = Ir.Add; left = l; right = r } in
  let diamond =
    [ b "n" (Ir.Param "N0");
      b "half" (add (Ir.BindingRef "n") (Ir.BindingRef "n")) ] in
  let closed =
    Init_order.closed [ ("A", Ir.Deterministic (Ir.BindingRef "half")) ]
      ~bindings:diamond in
  Alcotest.(check bool) "a diamond closes over its parameter" true
    (closed = [ ("A", add (Ir.Param "N0") (Ir.Param "N0")) ])

(* The same guard in [Autodiff.binding_reach], which the state derivative
   uses to ask whether a binding's body reaches a compartment: on a cycle among
   bindings its recursion did not end. Reached through
   [differentiate_rate_state] on a rate that reads a cyclic binding. *)
let test_binding_reach_cycle_is_named () =
  let b name e : Ir.binding = { bname = name; bexpr = e } in
  let add l r = Ir.BinOp { op = Ir.Add; left = l; right = r } in
  let bindings =
    [ b "a" (Ir.BindingRef "b"); b "b" (add (Ir.BindingRef "a") (Ir.Pop "S")) ] in
  let rate = Ir.BinOp { op = Ir.Mul; left = Ir.Param "beta"; right = Ir.BindingRef "a" } in
  (* Two routes to the bindings: the derivative recursing into a body, and,
     under a nonsmooth operator, [binding_reach] asking whether the body
     reaches the state at all. *)
  let under_abs =
    Ir.BinOp { op = Ir.Mul; left = Ir.Param "beta";
               right = Ir.UnOp { op = Ir.Abs; arg = Ir.BindingRef "a" } } in
  List.iter (fun (what, rate) ->
    let prev = Sys.signal Sys.sigalrm
        (Sys.Signal_handle (fun _ -> raise Compile_timed_out)) in
    let restore () = ignore (Unix.alarm 0); Sys.set_signal Sys.sigalrm prev in
    match ignore (Unix.alarm 5);
      Autodiff.differentiate_rate_state rate [ "S" ] [] [] bindings with
    | _ -> restore (); Alcotest.failf "%s: a binding cycle was differentiated" what
    | exception Failure msg ->
      restore ();
      Alcotest.(check bool) (what ^ ": names the cycle: " ^ msg) true
        (contains_substring ~needle:"a -> b -> a" msg)
    | exception Compile_timed_out ->
      restore (); Alcotest.failf "%s: did not terminate on a binding cycle" what
    | exception Stack_overflow ->
      restore (); Alcotest.failf "%s: stack overflow on a binding cycle" what)
    [ ("derivative", rate); ("binding_reach under abs", under_abs) ];
  (* Non-vacuity: the acyclic version differentiates, with a term for S. *)
  let acyclic = [ b "b" (add (Ir.Param "k") (Ir.Pop "S")); b "a" (Ir.BindingRef "b") ] in
  Alcotest.(check bool) "an acyclic chain reaches S" true
    (List.mem_assoc "S" (Autodiff.differentiate_rate_state rate [ "S" ] [] [] acyclic))

let test_init_chain_is_accepted () =
  (* Non-vacuity for the two above: the same shape without the back edge is a
     legal chain and must compile. *)
  let m = compile_expect_ok (init_dep_model ~init:"A = A0\n  B = A0 - A") in
  Alcotest.(check int) "both entries survive to the IR"
    2 (List.length m.Ir.initial_conditions)

let test_ic_grad_differentiates_the_closed_expression () =
  (* `B = A0 - A` with `A = A0`: B is identically 0, so ∂B/∂A0 = 0 and the seed
     must carry either nothing for B or a gradient that evaluates to 0. A `Grad`
     entry of a non-zero constant here is the raw-expression bug. *)
  let m = compile_expect_ok (init_dep_model ~init:"A = A0\n  B = A0 - A") in
  let rec eval_const (e : Ir.expr) = match e with
    | Ir.Const f -> Some f
    | Ir.BinOp { op = Ir.Sub; left; right } ->
      (match eval_const left, eval_const right with
       | Some l, Some r -> Some (l -. r) | _ -> None)
    | Ir.BinOp { op = Ir.Add; left; right } ->
      (match eval_const left, eval_const right with
       | Some l, Some r -> Some (l +. r) | _ -> None)
    | _ -> None
  in
  (match List.assoc_opt "B" m.Ir.ic_grad with
   | None -> ()  (* no seed for B at all: also ∂B/∂A0 = 0 *)
   | Some grad ->
     (match List.assoc_opt "A0" grad with
      | None -> ()
      | Some (Ir.DEGrad e) ->
        (match eval_const e with
         | Some v ->
           Alcotest.(check (float 1e-12))
             "∂B/∂A0 must be 0 — B is identically 0" 0.0 v
         | None ->
           Alcotest.failf
             "∂B/∂A0 did not fold to a constant; the closed expression should \
              be `1 - 1`")
      | Some (Ir.DEUnsupported _) ->
        Alcotest.failf "∂B/∂A0 should be differentiable, got Unsupported"));
  (* Non-vacuity: ∂A/∂A0 is 1, so the pass ran and emitted something. *)
  (match List.assoc_opt "A" m.Ir.ic_grad with
   | Some grad ->
     (match List.assoc_opt "A0" grad with
      | Some (Ir.DEGrad e) ->
        (match eval_const e with
         | Some v -> Alcotest.(check (float 1e-12)) "∂A/∂A0 = 1" 1.0 v
         | None -> Alcotest.failf "∂A/∂A0 did not fold to a constant")
      | _ -> Alcotest.failf "expected a ∂A/∂A0 gradient")
   | None -> Alcotest.failf "no ic_grad for A — the IC autodiff pass did not run")

(* ── Initial-state laws: `comp ~ D(...)` in `init { }` ──────────────────────
   An initial condition may be drawn rather than computed. `~` reads "is
   distributed as" for parameter priors and observation likelihoods too, and
   the same `D(kw = ...)` grammar is reused, so the tests below are about
   which laws are admissible where: the part a shared grammar cannot decide.

   Three refusals, each a class that would otherwise be a silent wrong answer:

   1. a law the initial-state vocabulary does not have (E343). The observation
      vocabulary is wider on purpose: `bernoulli` / `beta` / `beta_binomial`
      describe a measurement of a compartment, not the compartment itself.
   2. a law whose support does not match the compartment's kind (E344), in
      both directions, and the `count`-parameter-as-a-Binomial-`p` case
      (gh#719), whose clamped log-density offset is made a compile error.
   3. a law on the `balance { }` target (E345): the balance stage overwrites
      its target after every substep, so the draw is discarded and the model
      reads stochastic while behaving deterministically. *)

let init_law_model ?(extra_params = "") ?(balance = "") ~init () = Printf.sprintf {|
time_unit = 'days
compartments { S, I, R, W : real }
parameters {
  beta  : rate        in [0.001, 2.0]
  gamma : rate        in [0.001, 1.0]
  decay : rate        in [0.001, 1.0]
  N0    : count       in [10, 100000]
  I0    : count       in [1, 1000]
  frac  : probability in [0, 1]
  W0    : real        in [0, 100]
  W0_sd : real        in [0.001, 50]%s
}
transitions {
  infection : S --> I @ beta * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
ode { W = gamma * I - decay * W }
init { %s }
%s
simulate { from = 0 'days  to = 10 'days }
|} extra_params init balance

let test_init_law_poisson_binomial_negbin_and_normal_compile () =
  let m = compile_expect_ok (init_law_model
    ~init:"S = N0 - I - R\n  I ~ poisson(rate = I0)\n  \
           R ~ binomial(n = N0, p = frac)\n  \
           W ~ normal(mean = W0, sd = W0_sd)" ()) in
  let law name = Ir.init_spec_law_name (List.assoc name m.Ir.initial_conditions) in
  Alcotest.(check (option string)) "I is a poisson draw" (Some "poisson") (law "I");
  Alcotest.(check (option string)) "R is a binomial draw" (Some "binomial") (law "R");
  Alcotest.(check (option string)) "W is a normal draw" (Some "normal") (law "W");
  Alcotest.(check (option string)) "S stays computed" None (law "S")

let test_init_law_neg_binomial_compiles () =
  let m = compile_expect_ok (init_law_model
    ~extra_params:"\n  k : positive in [0.1, 100]"
    ~init:"I ~ neg_binomial(mean = I0, r = k)" ()) in
  Alcotest.(check (option string)) "I is a neg_binomial draw"
    (Some "neg_binomial") (Ir.init_spec_law_name (List.assoc "I" m.Ir.initial_conditions))

let test_init_law_arguments_carry_a_gradient () =
  (* A law is a sampler, a density and a gradient. If the autodiff pass did
     not visit the law's arguments, `initial_state_logpdf_grad` would be
     identically zero on I0 — the silent-bias class, and invisible from the
     value alone. *)
  let m = compile_expect_ok (init_law_model
    ~init:"I ~ poisson(rate = I0)" ()) in
  match List.assoc "I" m.Ir.initial_conditions with
  | Ir.InitCount (Ir.InitPoisson l) ->
    (match List.assoc_opt "I0" l.Ir.rate.Ir.grad with
     | Some (Ir.DEGrad (Ir.Const 1.0)) -> ()
     | Some (Ir.DEGrad _) ->
       Alcotest.fail "expected drate/dI0 to be the constant 1"
     | Some (Ir.DEUnsupported _) ->
       Alcotest.fail "drate/dI0 should be differentiable, got Unsupported"
     | None -> Alcotest.fail "no drate/dI0 emitted — the init-law autodiff pass did not run")
  | _ -> Alcotest.fail "I should be a count law"

let test_init_law_observation_only_family_rejected () =
  compile_expect_error_code ~code:"E343" ~contains:"observation likelihood"
    (init_law_model ~init:"I ~ bernoulli(p = frac)" ())

(** `diagnostic_test` describes a measurement, so it is not an initial-state
    law: E343, naming `diagnostic_test` as an observation likelihood, and no
    second diagnostic from the probability check or the binomial it rewrites to.
    gh#1337 *)
let test_init_law_diagnostic_test_rejected () =
  let src = init_law_model
    ~init:"S = N0 - I - R\n  I ~ diagnostic_test(base = binomial(n = N0, p = frac), \
           sens = 0.9, spec = 0.95)" () in
  compile_expect_error_code ~code:"E343"
    ~contains:"`diagnostic_test` is an observation likelihood" src;
  let codes =
    Compiler.collect_diagnostics ~name:"init-diagnostic-test" src
    |> List.filter_map (fun (d : Diagnostics.diagnostic) ->
         if d.Diagnostics.severity = Diagnostics.Error then Some d.Diagnostics.code
         else None) in
  Alcotest.(check (list string)) "one error, E343" [ "E343" ] codes

let test_init_law_continuous_on_integer_rejected () =
  compile_expect_error_code ~code:"E344" ~contains:"declared an integer compartment"
    (init_law_model ~init:"I ~ normal(mean = W0, sd = W0_sd)" ())

let test_init_law_count_on_real_rejected () =
  compile_expect_error_code ~code:"E344" ~contains:"declared real"
    (init_law_model ~init:"W ~ poisson(rate = I0)" ())

let test_init_law_binomial_p_must_be_a_probability () =
  (* gh#719: a `count` in the Binomial `p` position clamps to 1 - 1e-10 and
     charges log(1e-10) per individual outside the compartment. The message
     must name the parameter and its declared kind. *)
  compile_expect_error_code ~code:"E344" ~contains:"'I0', declared `count`"
    (init_law_model ~init:"I ~ binomial(n = N0, p = I0)" ())

let test_init_law_on_balance_target_rejected () =
  compile_expect_error_code ~code:"E345" ~contains:"balance"
    (init_law_model ~balance:"balance { S = N0 - I - R }"
       ~init:"S ~ poisson(rate = I0)" ())

let test_init_law_missing_argument_rejected () =
  compile_expect_error_code ~code:"E250" ~contains:"missing required argument 'rate'"
    (init_law_model ~init:"I ~ poisson(lambda = I0)" ())

(* ── gh#98: ISO date out-of-range validation ─────────────────────────────────
   parse_iso_date did no month/day range check, so `date("2020-02-30")`
   silently shifted to a garbage day offset with no diagnostic. Out-of-range
   dates must produce a named diagnostic (E223). *)

let date_model ~date = Printf.sprintf {|
time_unit = 'days
origin = date("2020-01-01")
compartments { S, I, V }
parameters {
  beta     : rate        in [0, 1]
  vacc_cov : probability in [0, 1]
}
transitions { inf : S --> I @ beta * S * I }
interventions {
  sia : transfer(fraction = vacc_cov, from = S, to = V)
        at [ date("%s") ]
}
init { S = 100  I = 1 }
simulate { from = origin  to = add_calendar_years(origin, 2) }
|} date

let test_date_invalid_day_rejected () =
  compile_expect_error_code ~code:"E223" ~contains:"2020-02-30"
    (date_model ~date:"2020-02-30")

let test_date_invalid_month_rejected () =
  compile_expect_error_code ~code:"E223" ~contains:"2020-13-01"
    (date_model ~date:"2020-13-01")

let test_date_feb29_leap_year_ok () =
  (* 2020 is a leap year: Feb 29 is valid and must compile. *)
  let _ = compile_expect_ok (date_model ~date:"2020-02-29") in
  ()

let test_date_feb29_non_leap_year_rejected () =
  (* 2021 is not a leap year: Feb 29 must be rejected. *)
  compile_expect_error_code ~code:"E223" ~contains:"2021-02-29"
    (date_model ~date:"2021-02-29")

let test_sum_var_shadows_transition_index_rejected () =
  (* A `sum` bound variable that reuses the enclosing transition's index var
     silently rebinds (first-match-wins env), turning a per-stratum term into a
     global sum. Must be rejected (E283). *)
  let src =
    "time_unit = 'days\n\
     compartments { S, I, R }\n\
     dimensions { patch = [a, b, c] }\n\
     stratify(by = patch)\n\
     parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
     let N[p in patch] = S[p] + I[p] + R[p]\n\
     transitions {\n\
     \  infection[p in patch] : S[p] --> I[p] @ beta * S[p] * sum(p in patch, I[p] / N[p])\n\
     \  recovery[p in patch]  : I[p] --> R[p] @ gamma * I[p]\n\
     }\n\
     init { S[a] = 99  I[a] = 1  S[b] = 100  S[c] = 100 }\n\
     simulate { from = 0 'days  to = 10 'days }\n"
  in
  compile_expect_error_code ~code:"E283" ~contains:"shadow" src

(* ── gh#495: a binder shadowing a declared global ───────────────────────────
   E283's scope was the four *binding* sources (nested binder, transition
   binder, stream index, enclosing shaped-`let` index). A binder that reuses a
   declared parameter / compartment / `let` / table / forcing name fell outside
   it, and the result was not a shadowing error but a claim about a level:

     sum(gamma in age, gamma * I[gamma])     with `gamma : rate` declared
     → E100: undeclared name 'adult'

   `adult` is declared — it is a level of `age`, right there in `dimensions {}`.
   The binder substituted the level in for `gamma`, the substituted identifier
   resolved against nothing, and the error blamed a name the user did write but
   in a role they never intended. Its hint ("add a declaration in
   compartments/parameters/…") is actively wrong: declaring a compartment named
   `adult` is not the fix.

   The mistake is at the binder, so that is where it is reported. *)
let sum_binder_shadows_param_src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate in [0,2]  gamma : rate in [0,1] }
    let N[a in age] = S[a] + I[a]
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a] * sum(gamma in age, gamma * I[gamma]) / N[a]
    }
    init { S[child]=99 I[child]=1 S[adult]=100 }
    simulate { from = 0 'days to = 10 'days }
  |}

let test_gh495_binder_shadowing_a_parameter_is_e283 () =
  compile_expect_error_code ~code:"E283"
    ~contains:"shadows the declared parameter 'gamma'"
    sum_binder_shadows_param_src

(* The level name must not appear as an undeclared identifier. Without this the
   test above would pass while E100 still fired alongside — the symptom the
   issue is actually about is the misleading second diagnostic, not the absence
   of the first. *)
let test_gh495_level_name_is_not_reported_as_undeclared () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh495" sum_binder_shadows_param_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E283 but compile succeeded"
  | Error e ->
    Alcotest.(check bool)
      (Printf.sprintf "no E100 blaming a dimension level, got: %s" e)
      false (contains_substring ~needle:"undeclared name 'adult'" e
             || contains_substring ~needle:"undeclared name 'child'" e)

(* The binder is where the mistake is, so that is where the caret goes. The
   `sum(gamma in age, …)` binder is on line 9 of the source above.

   Asserted on the E283 payload (via [line_of_code]), not on the whole error
   text: the defect's E100s are on line 9 as well, so a bare `"line":9`
   substring check would pass without the fix. *)
let test_gh495_e283_is_located_at_the_binder () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh495_loc" sum_binder_shadows_param_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E283 but compile succeeded"
  | Error e ->
    Alcotest.(check (option int))
      (Printf.sprintf "E283 is located on the binder's line, got: %s" e)
      (Some 9) (line_of_code ~code:"E283" e)

(* Compartments and `let`s are the other two names the hint names, so both are
   pinned; a check that only consulted the parameter table would pass the case
   above and miss these. *)
let shadow_model ~binder = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate in [0,2] }
    let N[a in age] = S[a] + I[a]
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a] * sum(%s in age, I[%s]) / N[a]
    }
    init { S[child]=99 I[child]=1 S[adult]=100 }
    simulate { from = 0 'days to = 10 'days }
  |} binder binder

let test_gh495_binder_shadowing_a_compartment_is_e283 () =
  compile_expect_error_code ~code:"E283"
    ~contains:"shadows the declared compartment 'I'" (shadow_model ~binder:"I")

let test_gh495_binder_shadowing_a_let_is_e283 () =
  compile_expect_error_code ~code:"E283"
    ~contains:"shadows the declared let binding 'N'" (shadow_model ~binder:"N")

(* Negative control: a binder that collides with nothing must still compile,
   including one named after a dimension level. W103 already covers the
   let-vs-level case as a warning, and a binder named `child` does not produce
   the mangled-name symptom — narrowing that far is out of scope here, so it
   must stay legal. *)
let test_gh495_binder_named_after_a_level_still_compiles () =
  ignore (compile_expect_ok (shadow_model ~binder:"child"))

let test_sum_var_distinct_from_index_ok () =
  (* The normal pattern — sum var distinct from the transition index — compiles. *)
  let src =
    "time_unit = 'days\n\
     compartments { S, I, R }\n\
     dimensions { patch = [a, b, c] }\n\
     stratify(by = patch)\n\
     parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
     let N[p in patch] = S[p] + I[p] + R[p]\n\
     transitions {\n\
     \  infection[p in patch] : S[p] --> I[p] @ beta * S[p] * sum(q in patch, I[q] / N[q])\n\
     \  recovery[p in patch]  : I[p] --> R[p] @ gamma * I[p]\n\
     }\n\
     init { S[a] = 99  I[a] = 1  S[b] = 100  S[c] = 100 }\n\
     simulate { from = 0 'days  to = 10 'days }\n"
  in
  let _ = compile_expect_ok src in
  ()

(* ── Restricted sums: sum(v in d where P, body) (gh#185) ─────────────────── *)

(* 4 patches a,b,c,d; row-major dist. Patch a couples only to b (dist 30 < 50);
   c and d are at 99 (out of radius), and the self-term is excluded by q != p. *)
let where_radius_src =
  "time_unit = 'days\n\
   compartments { S, I, R }\n\
   dimensions { patch = [a, b, c, d] }\n\
   stratify(by = patch)\n\
   parameters { beta : rate in [0,2]  gamma : rate in [0,1]  rho : probability in [0,1] }\n\
   tables { dist[src: patch, dst: patch] : positive = [[0.0,30.0,99.0,99.0],[30.0,0.0,30.0,99.0],[99.0,30.0,0.0,30.0],[99.0,99.0,30.0,0.0]] }\n\
   let N[p in patch] = S[p] + I[p] + R[p]\n\
   transitions {\n\
   infection[p in patch] : S[p] --> I[p] @ beta * S[p] * (I[p]/N[p] + rho * sum(q in patch where dist[p,q] < 50 and q != p, I[q]/N[q]))\n\
   recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
   }\n\
   init { S[a]=99 I[a]=1 S[b]=100 S[c]=100 S[d]=100 }\n\
   simulate { from = 0 'days to = 30 'days }\n"

let rec pop_names acc (e : Ir.expr) = match e with
  | Ir.Pop n -> n :: acc
  | Ir.BinOp b -> pop_names (pop_names acc b.left) b.right
  | Ir.UnOp u -> pop_names acc u.arg
  | Ir.Cond c -> pop_names (pop_names (pop_names acc c.pred) c.then_) c.else_
  | Ir.Reduce ts -> List.fold_left pop_names acc ts
  | Ir.UncheckedDim r -> pop_names acc r.inner
  | _ -> acc

(* With the constant fold off, any pruning is purely from the `where` predicate
   (not the fold dropping zero-W terms) — so this pins sparsity-by-construction. *)
let test_where_radius_prunes () =
  with_fold_disabled (fun () ->
    let m = match Compiler.compile ~name:"where_radius" where_radius_src with
      | Ok m -> m
      | Error e -> Alcotest.failf "where-radius model should compile: %s" e in
    match List.find_opt (fun (t : Ir.transition) -> t.name = "infection_a") m.transitions with
    | None -> Alcotest.fail "no infection_a transition"
    | Some t ->
      let pops = pop_names [] t.rate in
      Alcotest.(check bool) "infection_a couples to I_b (in radius)" true  (List.mem "I_b" pops);
      Alcotest.(check bool) "infection_a does NOT couple to I_c"     false (List.mem "I_c" pops);
      Alcotest.(check bool) "infection_a does NOT couple to I_d"     false (List.mem "I_d" pops))

let test_where_fitted_threshold_rejected () =
  compile_expect_error_code ~code:"E284" ~contains:"fitted threshold"
    "time_unit = 'days\n\
     compartments { S, I, R }\n\
     dimensions { patch = [a, b, c] }\n\
     stratify(by = patch)\n\
     parameters { beta : rate in [0,2]  gamma : rate in [0,1]  thr : positive in [0,100] }\n\
     tables { dist[src: patch, dst: patch] : positive = [[0.0,30.0,99.0],[30.0,0.0,30.0],[99.0,30.0,0.0]] }\n\
     let N[p in patch] = S[p] + I[p] + R[p]\n\
     transitions {\n\
     infection[p in patch] : S[p] --> I[p] @ beta * S[p] * sum(q in patch where dist[p,q] < thr, I[q]/N[q])\n\
     recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
     }\n\
     init { S[a]=99 I[a]=1 S[b]=100 S[c]=100 }\n\
     simulate { from = 0 'days to = 10 'days }\n"

(* gh#239: E217 never ran over `sum(... where ...)` predicates. A parameter
   name in the predicate is treated as a literal level name by [eval_guard],
   matches no level, and silently drops the terms it was meant to select: here
   every patch's coupling sum kept only the `q == a` term, with no diagnostic.
   W202 stays silent because the sum is non-empty. *)
let gh239_src ~where_ =
  Printf.sprintf
    "time_unit = 'days\n\
     compartments { S, I, R }\n\
     dimensions { patch = [a, b, c] }\n\
     stratify(by = patch)\n\
     parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
     let N[p in patch] = S[p] + I[p] + R[p]\n\
     transitions {\n\
     infection[p in patch] : S[p] --> I[p] @ beta * S[p] * sum(q in patch where %s, I[q] / N[q])\n\
     recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
     }\n\
     init { S[a]=99 I[a]=1 S[b]=100 S[c]=100 }\n\
     simulate { from = 0 'days to = 10 'days }\n" where_

let test_gh239_parameter_in_sum_predicate_is_e217 () =
  compile_expect_error_code ~code:"E217" ~contains:"'beta', which is a parameter"
    (gh239_src ~where_:"q == beta or q == a")

let test_gh239_compartment_in_sum_predicate_is_e217 () =
  compile_expect_error_code ~code:"E217" ~contains:"'S', which is a compartment"
    (gh239_src ~where_:"q != S")

(* The same predicate inside a `let` body — a surface [check_guards] never
   walked either. *)
let test_gh239_parameter_in_let_sum_predicate_is_e217 () =
  compile_expect_error_code ~code:"E217" ~contains:"'beta', which is a parameter"
    "time_unit = 'days\n\
     compartments { S, I, R }\n\
     dimensions { patch = [a, b, c] }\n\
     stratify(by = patch)\n\
     parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
     let N[p in patch] = S[p] + I[p] + R[p]\n\
     let foi[p in patch] = sum(q in patch where q == beta, I[q] / N[q])\n\
     transitions {\n\
     infection[p in patch] : S[p] --> I[p] @ beta * S[p] * foi[p]\n\
     recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
     }\n\
     init { S[a]=99 I[a]=1 S[b]=100 S[c]=100 }\n\
     simulate { from = 0 'days to = 10 'days }\n"

(* Loop variables, enclosing binders and dimension levels stay legal. *)
let test_gh239_legal_sum_predicates_stay_clean () =
  List.iter (fun where_ ->
    match Compiler.compile ~name:"gh239_clean" (gh239_src ~where_) with
    | Ok _ -> ()
    | Error e -> Alcotest.failf "`where %s` must compile: %s" where_ e)
    ["q != p"; "q == a or q == b"; "q != p and q != c"]

let where_empty_src =
  "time_unit = 'days\n\
   compartments { S, I, R }\n\
   dimensions { patch = [a, b] }\n\
   stratify(by = patch)\n\
   parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
   tables { dist[src: patch, dst: patch] : positive = [[0.0, 99.0],[99.0, 0.0]] }\n\
   let N[p in patch] = S[p] + I[p] + R[p]\n\
   transitions {\n\
   infection[p in patch] : S[p] --> I[p] @ beta * S[p] * sum(q in patch where dist[p,q] < 50 and q != p, I[q]/N[q])\n\
   recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
   }\n\
   init { S[a]=99 I[a]=1 S[b]=100 }\n\
   simulate { from = 0 'days to = 10 'days }\n"

let test_where_empty_survivors_const_zero () =
  (* No in-radius non-self neighbour (b is at 99) ⇒ the coupling sum is empty.
     With the fold off, the empty `where` sum must lower to Const 0.0 — i.e.
     the rate references no infectious compartment at all. *)
  with_fold_disabled (fun () ->
    let m = match Compiler.compile ~name:"where_empty" where_empty_src with
      | Ok m -> m
      | Error e -> Alcotest.failf "empty-survivor model should compile: %s" e in
    let t = match List.find_opt (fun (t : Ir.transition) -> t.name = "infection_a") m.transitions with
      | Some t -> t | None -> Alcotest.fail "no infection_a transition" in
    let pops = pop_names [] t.rate in
    Alcotest.(check bool) "empty coupling sum → no I_a in rate" false (List.mem "I_a" pops);
    Alcotest.(check bool) "empty coupling sum → no I_b in rate" false (List.mem "I_b" pops))

(* Mask form: `where mask[p,q] != 0` over a precomputed 0/1 adjacency table.
   p0 couples to p1 (mask 1), not p2 (mask 0). *)
let where_mask_src =
  "time_unit = 'days\n\
   compartments { S, I, R }\n\
   dimensions { patch = [p0, p1, p2] }\n\
   stratify(by = patch)\n\
   parameters { beta : rate in [0,2]  gamma : rate in [0,1]  rho : probability in [0,1] }\n\
   tables { mask[src: patch, dst: patch] : positive = [[0.0,1.0,0.0],[1.0,0.0,1.0],[0.0,1.0,0.0]] }\n\
   let N[p in patch] = S[p] + I[p] + R[p]\n\
   transitions {\n\
   infection[p in patch] : S[p] --> I[p] @ beta * S[p] * (I[p]/N[p] + rho * sum(q in patch where mask[p,q] != 0, I[q]/N[q]))\n\
   recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
   }\n\
   init { S[p0]=999 I[p0]=1 S[p1]=1000 S[p2]=1000 }\n\
   simulate { from = 0 'days to = 50 'days }\n"

let test_where_mask_prunes () =
  with_fold_disabled (fun () ->
    let m = match Compiler.compile ~name:"where_mask" where_mask_src with
      | Ok m -> m
      | Error e -> Alcotest.failf "mask model should compile: %s" e in
    let t = match List.find_opt (fun (t : Ir.transition) -> t.name = "infection_p0") m.transitions with
      | Some t -> t | None -> Alcotest.fail "no infection_p0 transition" in
    let pops = pop_names [] t.rate in
    Alcotest.(check bool) "mask=1 neighbour I_p1 present" true  (List.mem "I_p1" pops);
    Alcotest.(check bool) "mask=0 neighbour I_p2 absent"  false (List.mem "I_p2" pops))

(* Boundary: a cell exactly at the threshold (dist[p0,p1] = 50) must be excluded
   by strict `< 50` — pins the float-comparison semantics. *)
let where_boundary_src =
  "time_unit = 'days\n\
   compartments { S, I, R }\n\
   dimensions { patch = [p0, p1] }\n\
   stratify(by = patch)\n\
   parameters { beta : rate in [0,2]  gamma : rate in [0,1]  rho : probability in [0,1] }\n\
   tables { dist[src: patch, dst: patch] : positive = [[0.0,50.0],[50.0,0.0]] }\n\
   let N[p in patch] = S[p] + I[p] + R[p]\n\
   transitions {\n\
   infection[p in patch] : S[p] --> I[p] @ beta * S[p] * (I[p]/N[p] + rho * sum(q in patch where dist[p,q] < 50 and q != p, I[q]/N[q]))\n\
   recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
   }\n\
   init { S[p0]=999 I[p0]=1 S[p1]=1000 }\n\
   simulate { from = 0 'days to = 50 'days }\n"

let test_where_boundary_excludes_equal () =
  with_fold_disabled (fun () ->
    let m = match Compiler.compile ~name:"where_boundary" where_boundary_src with
      | Ok m -> m
      | Error e -> Alcotest.failf "boundary model should compile: %s" e in
    let t = match List.find_opt (fun (t : Ir.transition) -> t.name = "infection_p0") m.transitions with
      | Some t -> t | None -> Alcotest.fail "no infection_p0 transition" in
    let pops = pop_names [] t.rate in
    Alcotest.(check bool) "dist == 50 excluded by strict `< 50`" false (List.mem "I_p1" pops))

(* E283 must also fire inside an indexed event: events share
   intervention_decl, and the shadowing guard must reach their binders as it
   reaches a transition's. *)
let test_event_sum_shadow_rejected () =
  compile_expect_error_code ~code:"E283" ~contains:"event"
    "time_unit = 'days\n\
     compartments { S, I, R }\n\
     dimensions { patch = [p0, p1] }\n\
     stratify(by = patch)\n\
     parameters { beta : rate in [0.0,2.0]  gamma : rate in [0.0,1.0] }\n\
     let N[p in patch] = S[p] + I[p] + R[p]\n\
     transitions {\n\
     infection[p in patch] : S[p] --> I[p] @ beta * S[p] * I[p] / N[p]\n\
     recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
     }\n\
     events {\n\
     seed[p in patch] : add(I, sum(p in patch, S[p])) at [10]\n\
     }\n\
     init { S[p0]=100 I[p0]=1 S[p1]=100 }\n\
     simulate { from = 0 'days to = 60 'days }\n"

(* The headline of gh#185: a where-restricted coupling sum whose body carries a
   parametric kernel is fittable — autodiff must differentiate it w.r.t. the
   kernel params. This proves the gradient flows through the pruned Reduce. *)
let fitted_kernel_src =
  "time_unit = 'days\n\
   compartments { S, I, R }\n\
   dimensions { patch = [p0, p1, p2] }\n\
   stratify(by = patch)\n\
   parameters {\n\
   beta  : rate     in [0.0, 2.0]\n\
   gamma : rate     in [0.0, 1.0]\n\
   G     : positive in [0.0, 10.0]\n\
   rho   : positive in [0.0, 5.0]\n\
   }\n\
   tables { dist[src: patch, dst: patch] : positive = [[0.0,30.0,99.0],[30.0,0.0,30.0],[99.0,30.0,0.0]] }\n\
   let N[p in patch] = S[p] + I[p] + R[p]\n\
   transitions {\n\
   infection[p in patch] : S[p] --> I[p] @ beta * S[p] * (I[p]/N[p] + G * sum(q in patch where dist[p,q] < 50 and q != p, dist[p,q]^(-rho) * I[q]/N[q]))\n\
   recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
   }\n\
   init { S[p0]=999 I[p0]=1 S[p1]=1000 S[p2]=1000 }\n\
   simulate { from = 0 'days to = 50 'days }\n"

let test_where_fitted_kernel_gradient () =
  let m = match Compiler.compile ~name:"fitted_kernel" fitted_kernel_src with
    | Ok m -> m
    | Error e -> Alcotest.failf "fitted-kernel model should compile: %s" e in
  let t = match List.find_opt (fun (t : Ir.transition) -> t.name = "infection_p0") m.transitions with
    | Some t -> t
    | None -> Alcotest.fail "no infection_p0 transition" in
  Alcotest.(check bool) "gradient w.r.t. coupling strength G flows through the where-Reduce"
    true (List.mem_assoc "G" t.rate_grad);
  Alcotest.(check bool) "gradient w.r.t. distance-decay rho flows through the where-Reduce"
    true (List.mem_assoc "rho" t.rate_grad)

(* W105: the per-(p,q) coupling antipattern (O(P²) transitions). The helper
   and test names below say W104; the code [warns_w104] checks is W105. *)
let perpair_src =
  "time_unit = 'days\n\
   compartments { S, I, R }\n\
   dimensions { patch = [a, b, c] }\n\
   stratify(by = patch)\n\
   parameters { kappa : rate in [0,2]  gamma : rate in [0,1] }\n\
   tables { w[src: patch, dst: patch] : positive = [[0.0,1.0,1.0],[1.0,0.0,1.0],[1.0,1.0,0.0]] }\n\
   let N[p in patch] = S[p] + I[p] + R[p]\n\
   transitions {\n\
   imp[p in patch, q in patch] : S[p] --> I[p] @ kappa * w[p,q] * I[q]/N[q]  where p != q\n\
   recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
   }\n\
   init { S[a]=99 I[a]=1 S[b]=100 S[c]=100 }\n\
   simulate { from = 0 'days to = 10 'days }\n"

let warns_w104 src =
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name:"w104" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "model should compile (W104 is a warning, not an error): %s" e
  | Ok d ->
    List.exists (fun (dg : Diagnostics.diagnostic) ->
      dg.code = "W105" && dg.severity = Diagnostics.Warning) d.ctx.diags.diags

let test_w104_perpair_warns () =
  Alcotest.(check bool) "W104 fires on the per-(p,q) coupling form" true (warns_w104 perpair_src)

let test_w104_summed_no_warn () =
  (* the summed-rate `where` form (where_radius_src) must not trip W105 *)
  Alcotest.(check bool) "W104 silent on the summed-rate form" false (warns_w104 where_radius_src)

(* ── W104: absolute path in a forcing `data =` reference (gh#307) ──────────────
   W104 already flags absolute `read(...)` table/dimension paths; a forcing's
   file-backed `data =` loader shares the same `read_csv_rows` chokepoint, so the
   same portability warning fires on it too. These tests pin (a) that W104 fires
   on an absolute forcing `data =` path and (b) that the message names the
   forcing construct rather than misattributing the mistake to `read()`. The
   model reads a non-existent absolute file, so E200/E227 also fire — we look at
   the diagnostic list directly (via [collect_diagnostics], which does not abort
   on errors) rather than compiling to completion. *)

let forcing_data_model ~path =
  Printf.sprintf
    {|
    time_unit = 'days
    compartments { S, E, I, R }
    let N = S + E + I + R
    parameters { beta : rate  sigma : rate  gamma : rate  N0 : count  I0 : count }
    forcing {
      clim : interpolated 'ratio {
        data      = "%s"
        time_col  = "t"
        value_col = "force"
        method    = linear
      }
    }
    transitions {
      infection   : S --> E @ beta * clim(t) * S * I / N
      progression : E --> I @ sigma * E
      recovery    : I --> R @ gamma * I
    }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 10 'days }
  |}
    path

let test_w104_forcing_data_absolute_warns () =
  (* Path deliberately contains neither "forcing" nor "read" so the message-text
     assertions test the construct label, not an incidental filename match. *)
  let diags =
    Compiler.collect_diagnostics ~name:"w104_forcing"
      (forcing_data_model ~path:"/abs/beta_series.tsv") in
  let w104 =
    List.filter (fun (d : Diagnostics.diagnostic) ->
      d.code = "W104" && d.severity = Diagnostics.Warning) diags in
  Alcotest.(check int)
    "W104 fires once on the absolute forcing data path" 1 (List.length w104);
  match w104 with
  | [ d ] ->
    Alcotest.(check bool) "W104 message names the forcing data reference" true
      (contains_substring ~needle:"forcing data" d.message);
    Alcotest.(check bool) "W104 message does not misattribute to read()" false
      (contains_substring ~needle:"read()" d.message)
  | _ -> Alcotest.fail "expected exactly one W104 diagnostic"

let test_w104_forcing_data_relative_no_warn () =
  (* A relative forcing data path is portable — no W104, even though the file
     does not exist here (E200/E227 still fire). *)
  let diags =
    Compiler.collect_diagnostics ~name:"w104_forcing_rel"
      (forcing_data_model ~path:"data/beta_series.tsv") in
  Alcotest.(check int) "no W104 on a relative forcing data path"
    0 (count_diags_with_code diags "W104")

(* ── gh#204 reactive interventions ──────────────────────────────────────── *)

(* A full, valid model whose only variable is the reactive_interventions body. *)
let reactive_model_with body = Printf.sprintf {|
time_unit = 'days
compartments { S, I, V }
let N = S + I + V
parameters { beta : rate  thr : count  cov : probability  N0 : count  I0 : count }
transitions { infection : S --> I @ beta * S * I / N }
observations {
  weekly {
    columns       { time : time, weekly : count }
    covers        = closing_at(time, 7 'days)
    projected     = incidence(infection)
    emit_schedule = every 7 'days
    weekly        ~ poisson(rate = projected)
  }
}
reactive_interventions { %s }
init { S = N0 - I0  I = I0 }
simulate { from = 0 'days  to = 60 'days }
|} body

(* Positive lowering + the indexed-expansion shape are pinned by the committed
   goldens, not by duplicated inline model strings: `make check-reactive-golden`
   asserts tests/fixtures/reactive/*.camdl compiles byte-for-byte to the
   committed ir/*.ir.json, and rust/crates/ir reactive_golden deserialises those
   and asserts the fields (FireSource::Reactive, TriggerExpr, after/once,
   stratified expansion, indexed stream/targets). The inline OCaml tests below
   stay focused on the default-shape and the negative diagnostics. *)

let test_reactive_observed_is_latest () =
  (* observed(stream) (no window) lowers to the Latest reducer. *)
  let m = compile_expect_ok (reactive_model_with
    "sia : when observed(weekly) >= thr {\n\
     \  action = transfer(fraction = cov, from = S, to = V)\n\
     }") in
  let iv = List.find (fun (i : Ir.intervention) -> i.Ir.name = "sia")
             m.Ir.interventions in
  (match iv.Ir.fire with
   | Ir.Reactive { Ir.when_ = Ir.TECmp (Ir.TQObserved { window; reducer; _ }, _, _); _ } ->
     Alcotest.(check bool) "no window" true (window = None);
     Alcotest.(check bool) "reducer = latest" true (reducer = Ir.RedLatest)
   | _ -> Alcotest.fail "expected reactive observed() trigger");
  (* defaults: once defaults to true. *)
  (match iv.Ir.fire with
   | Ir.Reactive t ->
     Alcotest.(check bool) "once defaults true" true t.Ir.once
   | _ -> Alcotest.fail "expected reactive")

let test_reactive_scope_key_removed () =
  (* gh#204: there is no `scope` reactive key; latent-scope (scope =
     particle) triggers are not supported. Writing it must fail with the
     migration diagnostic E106, not lower silently to a trigger the runtime
     would ignore. *)
  compile_expect_error_code ~code:"E106" ~contains:"scope"
    (reactive_model_with
      "sia : when observed(weekly) >= thr {\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       \  scope  = exogenous\n\
       }")

let test_reactive_observed_in_rate_rejected () =
  (* observed() in a transition rate (a model expression, not a trigger) must
     be rejected with a targeted message, not silently lowered. *)
  compile_expect_error_code ~code:"E278" ~contains:"observed"
    {|
time_unit = 'days
compartments { S, I }
let N = S + I
parameters { beta : rate  N0 : count  I0 : count }
observations {
  weekly {
    columns       { time : time, weekly : count }
    covers        = closing_at(time, 7 'days)
    projected     = incidence(infection)
    emit_schedule = every 7 'days
    weekly        ~ poisson(rate = projected)
  }
}
transitions { infection : S --> I @ beta * observed(weekly) * S * I / N }
init { S = N0 - I0  I = I0 }
simulate { from = 0 'days  to = 10 'days }
|}

let test_reactive_once_with_cooldown_rejected () =
  compile_expect_error_code ~code:"E276" ~contains:"cooldown"
    (reactive_model_with
      "sia : when observed(weekly) >= thr {\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       \  once = true\n\
       \  cooldown = 30 'days\n\
       }")

let test_reactive_negative_after_rejected () =
  compile_expect_error_code ~code:"E274" ~contains:"after"
    (reactive_model_with
      "sia : when observed(weekly) >= thr {\n\
       \  after = -5 'days\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       \  once = true\n\
       }")

let test_reactive_non_comparison_when_rejected () =
  (* A `when` that is not a comparison (here a bare observed()) is rejected:
     the predicate must be boolean (a comparison). *)
  compile_expect_error_code ~code:"E273" ~contains:"comparison"
    (reactive_model_with
      "sia : when observed(weekly) {\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       }")

let test_reactive_unknown_stream_rejected () =
  (* A trigger referencing an observation stream no `observations {}` declares. *)
  compile_expect_error_code ~code:"E279" ~contains:"nope"
    (reactive_model_with
      "sia : when observed(nope) >= thr {\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       }")

let test_reactive_negative_window_rejected () =
  compile_expect_error_code ~code:"E274" ~contains:"window"
    (reactive_model_with
      "sia : when sum_observed(weekly, window = -5 'days) >= thr {\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       }")

(* gh#1321: a reactive threshold that is neither a constant nor a parameter
   has its own code, E378, rather than sharing E272 with unrelated errors. *)
let test_gh1321_nonconstant_threshold_is_e378 () =
  compile_expect_error_code ~code:"E378" ~contains:"trigger threshold"
    (reactive_model_with
      "sia : when observed(weekly) >= 2 * thr {\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       }")

(* gh#1326: a threshold that is a compile-time constant is that number,
   whether written as a literal, as arithmetic on literals, or as a `let`
   with or without a declared kind. *)
let test_gh1326_constant_let_threshold () =
  let threshold_of lets threshold =
    let src =
      lets ^ "\n" ^
        (reactive_model_with (Printf.sprintf
          "sia : when observed(weekly) >= %s {\n\
           \  action = transfer(fraction = cov, from = S, to = V)\n\
           }" threshold)) in
    let m = compile_expect_ok src in
    match (List.find (fun (i : Ir.intervention) -> i.Ir.name = "sia")
             m.Ir.interventions).Ir.fire with
    | Ir.Reactive { Ir.when_ = Ir.TECmp (_, _, t); _ } -> t
    | _ -> Alcotest.fail "expected a reactive comparison"
  in
  List.iter (fun (lets, threshold) ->
      Alcotest.(check bool)
        (Printf.sprintf "%s >= %s is the constant 2" lets threshold) true
        (threshold_of lets threshold = Ir.TTConst 2.0))
    [ ("let k2 = 2", "k2");
      ("let k2 : count = 2", "k2");
      ("let k1 = 1\nlet k2 = k1 + 1", "k2");
      ("", "1 + 1") ]

(* gh#1321: a stratified compartment left unindexed in a stoichiometry has
   its own code, E377, rather than sharing E272 with the cadence form. *)
let test_gh1321_unindexed_stoich_is_e377 () =
  compile_expect_error_code ~code:"E377"
    ~contains:"stratified but used without indices"
    {|
time_unit = 'days
compartments { S, I }
dimensions { age = [child, adult] }
stratify(by = age)
parameters { beta : rate }
transitions { infection : S --> I @ beta }
init { S[child] = 10  S[adult] = 10  I[child] = 1 }
simulate { from = 0 'days  to = 60 'days }
|}

(* gh#1327: the E377 report names the transition and points at it, so in a
   model with many transitions the author need not search for the one that
   names `I` bare. *)
let test_gh1327_unindexed_stoich_located () =
  let src = {|
time_unit = 'days
compartments { S, I }
dimensions { age = [child, adult] }
stratify(by = age)
parameters { beta : rate }
transitions {
  recovery_like : S[child] --> S[adult] @ beta
  infection : S[child] --> I @ beta
}
init { S[child] = 10  S[adult] = 10  I[child] = 1 }
simulate { from = 0 'days  to = 60 'days }
|} in
  match List.filter (fun (d : Diagnostics.diagnostic) -> d.Diagnostics.code = "E377")
          (Compiler.collect_diagnostics ~name:"gh1327" src) with
  | [d] ->
    if not (contains_substring ~needle:"transition 'infection'" d.Diagnostics.message)
    then Alcotest.failf "the report does not name the transition: %s"
        d.Diagnostics.message;
    if d.Diagnostics.loc = Diagnostics.no_loc then
      Alcotest.fail "the report has no source location";
    Alcotest.(check int) "points at the transition's line" 9
      d.Diagnostics.loc.Diagnostics.line
  | ds -> Alcotest.failf "expected one E377, got %d" (List.length ds)

(* gh#1321: the E272 hint for a bare `at = [...]` cadence suggested
   `emit_schedule = at [t1, t2, ...] 'unit`, which is itself a syntax error.
   The suggestion the hint quotes must compile when written in place of the
   bare field. *)
let test_gh1321_bare_at_hint_compiles () =
  let model field = Printf.sprintf {|
time_unit = 'days
compartments { S, I }
parameters { beta : rate  N0 : count  I0 : count }
transitions { infection : S --> I @ beta * S * I / (S + I) }
observations {
  weekly {
    columns       { time : time, weekly : count }
    covers        = closing_at(time, 7 'days)
    projected     = incidence(infection)
    %s
    weekly        ~ poisson(rate = projected)
  }
}
init { S = N0 - I0  I = I0 }
simulate { from = 0 'days  to = 60 'days }
|} field in
  let diags =
    Compiler.collect_diagnostics ~name:"gh1321_bare_at"
      (model "at = [7 'days, 14 'days]") in
  let hint =
    match List.find_opt (fun (d : Diagnostics.diagnostic) -> d.code = "E272")
            diags with
    | Some { hint = Some h; _ } -> h
    | _ -> Alcotest.fail "expected an E272 diagnostic with a hint" in
  (* The first backtick-quoted span of the hint is the suggested field. *)
  let suggested =
    match String.split_on_char '`' hint with
    | _ :: s :: _ -> s
    | _ -> Alcotest.failf "hint quotes no suggestion: %s" hint in
  ignore (compile_expect_ok (model suggested))

(* gh#1101: a trigger's `window` is a fixed span and `after`/`cooldown` are
   offsets from a firing instant, all folded to one number at compile time.
   Under an origin a calendar duration there would silently mean the average
   month or year (30.436875 / 365.2425 days), so each is refused with E321;
   without an origin it stays an average length, as for every other
   anchored-only calendar rule. *)
let reactive_anchored_with ?(origin = {|origin = date("2024-01-01")|})
    ?(lets = "") body =
  let src = reactive_model_with body in
  (* Insert the origin and any `let`s right after the `time_unit` line. *)
  let marker = "time_unit = 'days\n" in
  let i = String.length marker in
  assert (String.sub src 1 i = marker);
  String.sub src 0 (1 + i) ^ origin ^ "\n" ^ lets ^ "\n"
  ^ String.sub src (1 + i) (String.length src - 1 - i)

let test_gh1101_calendar_trigger_durations_rejected () =
  List.iter (fun (lets, body, contains) ->
    expect_error_code ~code:"E321" ~contains
      (reactive_anchored_with ~lets body))
    [ "",
      "sia : when sum_observed(weekly, window = 1 'months) >= thr {\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       }",
      "as `window`";
      "",
      "sia : when sum_observed(weekly, window = 1 'years) >= thr {\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       }",
      "as `window`";
      (* A window inside a compound predicate is still found. *)
      "",
      "sia : when observed(weekly) >= thr and \
       sum_observed(weekly, window = 2 'months) >= thr {\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       }",
      "as `window`";
      "",
      "sia : when observed(weekly) >= thr {\n\
       \  after = 1 'months\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       }",
      "as `after`";
      "",
      "sia : when observed(weekly) >= thr {\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       \  once = false\n\
       \  cooldown = 1 'months\n\
       }",
      "as `cooldown`";
      (* Laundered through a `let`: the classifier follows the binding. *)
      "let lag = 1 'months",
      "sia : when observed(weekly) >= thr {\n\
       \  after = lag\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       }",
      "as `after`" ]

let test_gh1101_fixed_trigger_durations_ok () =
  let body ~window ~after ~cooldown = Printf.sprintf
    "sia : when sum_observed(weekly, window = %s) >= thr {\n\
     \  after = %s\n\
     \  action = transfer(fraction = cov, from = S, to = V)\n\
     \  once = false\n\
     \  cooldown = %s\n\
     }" window after cooldown in
  (* Fixed spans under an origin compile. *)
  let _ = compile_expect_ok (reactive_anchored_with
    (body ~window:"28 'days" ~after:"3 'weeks" ~cooldown:"30 'days")) in
  (* Without an origin a calendar duration is an average length. *)
  let _ = compile_expect_ok (reactive_anchored_with ~origin:""
    (body ~window:"1 'months" ~after:"1 'months" ~cooldown:"1 'months")) in
  ()

let test_reactive_rolling_method_unsupported () =
  (* `.rolling(...)` method syntax does not exist in the DSL — a bare syntax
     error (E001), i.e. unsupported, not a reactive-specific diagnostic. *)
  compile_expect_error_code ~code:"E001" ~contains:""
    (reactive_model_with
      "sia : when weekly.rolling(14 'days) >= thr {\n\
       \  action = transfer(fraction = cov, from = S, to = V)\n\
       }")

let test_reactive_unknown_action_target_rejected () =
  (* The action target is validated by the same resolver as scheduled
     interventions — a transfer to an undeclared compartment is rejected as
     the undeclared name it is (E100), not by a reactive-specific path, and
     without a second diagnostic about the placeholder the first one leaves. *)
  let src = reactive_model_with
      "sia : when observed(weekly) >= thr {\n\
       \  action = transfer(fraction = cov, from = S, to = Nowhere)\n\
       }" in
  compile_expect_error_code ~code:"E100" ~contains:"Nowhere" src;
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"reactive_unknown_target" src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E100"
  | Error e ->
    Alcotest.(check bool) "no E264 beside the E100" false
      (contains_substring ~needle:"E264" e)

(* ── Declaration doc comments (#') ────────────────────────────────────────
   `#'` doc comments attach prose to the following compartment / parameter
   declaration. The prose is carried in the IR envelope's `docs` dictionary,
   outside the model body, and surfaces in `camdlc inspect`. Tests: a
   documented model compiles; the docs
   are IR-neutral (documented vs a stripped twin → byte-identical IR); a
   dangling `#'` is a hard error; and `inspect` renders the prose, including
   sharing one doc across an indexed param's expanded leaves. *)

let doc_model_src = {|
time_unit = 'days
dimensions {
  #' spatial patches under surveillance
  patch = [urban, rural]
}
compartments {
  #' fully susceptible
  S,
  #' infectious and shedding
  I,
  R
}
stratify(by = patch)
let N[p in patch] = S[p] + I[p] + R[p]
parameters {
  #' basic reproduction number (per patch)
  #' @symbol R_naught
  R0[patch] : positive in [1.0, 6.0]
  #' mean infectious period is 1/gamma
  #' @ref Anderson and May 1991
  gamma : rate in [0.01, 0.5]
  beta : rate in [0.001, 2.0]
}
transitions {
  #' force of infection, per patch
  infection[p in patch] : S[p] --> I[p] @ R0[p] * gamma * S[p] * I[p] / N[p]
  recovery[p in patch]  : I[p] --> R[p] @ gamma * I[p]
}
init { S[p in patch] = 1000  I[p in patch] = 10 }
simulate { from = 0 'days to = 90 'days }
|}

(* A non-stratified model with a documented observation stream — exercises `#'`
   on an `observations { }` declaration (a stratified obs needs a dim column,
   orthogonal to docs). *)
let doc_obs_src = {|
time_unit = 'days
compartments {
  #' susceptible
  S, I, R
}
let N = S + I + R
parameters { beta : rate in [0.001,1.0]  gamma : rate in [0.01,0.5]  rho : probability in [0.1,0.9] }
transitions {
  #' force of infection
  infection : S --> I @ beta * S * I / N
  recovery  : I --> R @ gamma * I
}
observations {
  #' weekly reported cases (Poisson reporting)
  cases {
    columns   { time : time, cases : count }
    covers    = closing_at(time, 7 'days)
    projected = incidence(infection)
    cases     ~ poisson(rate = rho * projected)
  }
}
quantities {
  #' peak prevalence
  peak_prev = max(I / N)
}
init { S = 1000  I = 10 }
simulate { from = 0 'days to = 90 'days }
|}

let test_doc_comment_compiles () =
  let _ : Ir.model = compile_expect_ok doc_model_src in
  ()

let test_doc_param_reaches_ir () =
  (* Parameter docs reach the model's envelope doc dictionary, which Rust
     consumers read. Keyed by base name (`R0`, not `R0_urban`):
     a stratified family shares one entry. *)
  let m = compile_expect_ok doc_model_src in
  let find n = List.assoc_opt n m.doc_index.di_parameters in
  (match find "R0" with
   | Some d ->
     Alcotest.(check (option string)) "R0 @symbol in the doc dictionary"
       (Some "R_naught") d.symbol
   | None -> Alcotest.fail "R0 missing from the doc dictionary");
  (match find "gamma" with
   | Some d ->
     Alcotest.(check (option string)) "gamma @ref in the doc dictionary"
       (Some "Anderson and May 1991") d.reference
   | None -> Alcotest.fail "gamma missing from the doc dictionary")

let test_doc_dangling_rejected () =
  (* a `#'` that precedes no declaration (sits before `}`) is a hard parse
     error — rejected, never silently accepted (no loose semantics). *)
  compile_expect_error_code ~code:"E001" ~contains:""
    {|
time_unit = 'days
compartments { S, I, R }
parameters {
  beta : rate
  #' orphan doc with no declaration after it
}
simulate { from = 0 'days to = 5 'days }
|}

let doc_inspect_output ?(src = doc_model_src) view =
  let detail =
    match Compiler.compile_detail_result ~name:"doc_inspect" src with
    | Ok d -> d
    | Error e -> Alcotest.failf "detail compile failed: %s" e
  in
  let buf = Buffer.create 512 in
  let ppf = Format.formatter_of_buffer buf in
  (match view with
   | `Params       -> Inspect.run_parameters   ppf detail.model detail.ctx
   | `Compartments -> Inspect.run_compartments ppf detail.model detail.ctx
   | `Transitions  -> Inspect.run_transitions  ppf detail.model detail.ctx None ~ascii:true
   | `Let name     -> Inspect.run_let          ppf detail.ctx name
   | `Summary      -> Inspect.run_summary       ppf detail.model detail.ctx detail.summary);
  Format.pp_print_flush ppf ();
  Buffer.contents buf

(* gh#508. `#'` was accepted on every declaration inside a block but rejected
   on a top-level `let` with a bare E001 — the one site with no structured
   place for the prose and, arguably, the site that needs it most: a derived
   quantity is where a modelling assumption hides. `let N = S + I + R` meaning
   "total population" versus "the currently-infectious denominator" changes the
   force of infection, and the expression cannot say which. *)
let doc_let_src = {|
time_unit = 'days
compartments { S, I, R }
#' total population, the force-of-infection denominator
#' @symbol \Pi
let N = S + I + R
#' effective contact rate after the behaviour brake
let beta_eff : rate = beta
parameters { beta : rate in [0.001,1.0]  gamma : rate in [0.01,0.5] }
transitions {
  infection : S --> I @ beta_eff * S * I / N
  recovery  : I --> R @ gamma * I
}
init { S = 1000  I = 10 }
simulate { from = 0 'days to = 90 'days }
|}

let test_doc_on_let_compiles () =
  (* Both `let` forms carry a doc: the plain binding and the `: rate`
     type-annotated one, which is a separate parser production. *)
  ignore (compile_expect_ok doc_let_src)

let test_doc_on_let_reaches_inspect () =
  (* A doc field that parses and then surfaces nowhere is the failure mode to
     guard against (gh#521 is that defect for contrasts), so assert the prose
     reaches `inspect --let`, not merely that it parses. *)
  let out = doc_inspect_output ~src:doc_let_src (`Let "N") in
  Alcotest.(check bool) "let doc prose reaches inspect --let" true
    (contains_substring ~needle:"total population" out);
  (* The needle must be the symbol, not the let's own name — `run_let` prints
     `lb.lname` in its header, so a needle of "N" is satisfied by the binding
     existing at all and passes with `ldoc` entirely unread (gh#527). *)
  Alcotest.(check bool) "@symbol on a let is split out and rendered" true
    (contains_substring ~needle:"\\Pi" out);
  (* The type-annotated form surfaces too — it is a different production. *)
  let out2 = doc_inspect_output ~src:doc_let_src (`Let "beta_eff") in
  Alcotest.(check bool) "typed let doc prose reaches inspect --let" true
    (contains_substring ~needle:"behaviour brake" out2)

(* gh#527. A typed `let` with a constant body is a model constant, and its `#'`
   prose must reach the doc index's `constants` category, which `camdl fit
   summary --parameters` lists. When the lift and the doc index used different
   predicates, a documented constant compiled with no documentation. *)
let doc_const_let_src = {|
time_unit = 'days
compartments { S, I, R }
#' waning immunity rate — mean 100-day protection
#' @ref Anderson & May 1991, ch. 6
let omega : rate = 0.01
#' the running total, which is not a constant and so not a parameter
let N = S + I + R
parameters { beta : rate in [0.001,1.0]  gamma : rate in [0.01,0.5] }
transitions {
  infection : S --> I @ beta * S * I / N
  recovery  : I --> R @ gamma * I
  waning    : R --> S @ omega * R
}
init { S = 1000  I = 10 }
simulate { from = 0 'days to = 90 'days }
|}

let test_const_let_doc_reaches_constant_legend () =
  let m = compile_expect_ok doc_const_let_src in
  (* The premise: `omega` really is lifted into the IR's constants. If this
     ever stops being true the doc assertion below is meaningless, so assert it
     rather than assume it. *)
  Alcotest.(check bool) "omega is lifted to an IR constant" true
    (List.exists (fun (c : Ir.constant) -> c.Ir.c_name = "omega") m.Ir.constants);
  Alcotest.(check bool) "a constant's doc is not in the parameter legend" false
    (List.mem_assoc "omega" m.Ir.doc_index.Ir.di_parameters);
  (match List.assoc_opt "omega" m.Ir.doc_index.Ir.di_constants with
   | None -> Alcotest.fail "const let's doc is missing from di_constants"
   | Some (d : Ir.doc) ->
     Alcotest.(check bool) "prose carried into the legend" true
       (match d.Ir.text with
        | Some t -> contains_substring ~needle:"waning immunity" t
        | None -> false);
     Alcotest.(check bool) "@ref carried into the legend" true
       (match d.Ir.reference with
        | Some r -> contains_substring ~needle:"Anderson & May" r
        | None -> false));
  (* Negative control. A non-constant `let` has no IR entity of its own, so it
     must not appear in either legend — otherwise the legend documents a name
     the model has no entity for. This is what keeps the doc index and
     `expand_constants` on the same predicate. *)
  Alcotest.(check bool) "a non-const let stays out of the parameter legend" false
    (List.mem_assoc "N" m.Ir.doc_index.Ir.di_parameters);
  Alcotest.(check bool) "a non-const let stays out of the constant legend" false
    (List.mem_assoc "N" m.Ir.doc_index.Ir.di_constants)

let test_doc_inspect_parameters () =
  let out = doc_inspect_output `Params in
  Alcotest.(check bool) "scalar param doc prose present" true
    (contains_substring ~needle:"mean infectious period is 1/gamma" out);
  (* The indexed param's single doc rides every expanded leaf (R0_urban,
     R0_rural), mirroring shared bounds. *)
  Alcotest.(check bool) "indexed param doc present" true
    (contains_substring ~needle:"basic reproduction number (per patch)" out);
  (* @symbol and @ref tags are split out and rendered. *)
  Alcotest.(check bool) "@symbol rendered" true
    (contains_substring ~needle:"R_naught" out);
  Alcotest.(check bool) "@ref rendered" true
    (contains_substring ~needle:"Anderson and May 1991" out)

let test_doc_refused_tag () =
  (* A number-bearing tag (@default/@plausible/@fixed) is a hard E111 that
     names the --params TOML migration; only @symbol/@ref are recognized. *)
  compile_expect_error_code ~code:"E111" ~contains:"@symbol"
    {|
time_unit = 'days
compartments { S, I }
parameters {
  #' transmission rate
  #' @default 0.3
  beta : rate
}
transitions { infection : S --> I @ beta * S }
init { S = 100 }
simulate { from = 0 'days to = 5 'days }
|}

let test_doc_inspect_compartments () =
  let out = doc_inspect_output `Compartments in
  Alcotest.(check bool) "compartment doc prose present" true
    (contains_substring ~needle:"fully susceptible" out);
  Alcotest.(check bool) "second compartment doc present" true
    (contains_substring ~needle:"infectious and shedding" out)

let test_doc_inspect_transition () =
  let out = doc_inspect_output `Transitions in
  Alcotest.(check bool) "transition doc present" true
    (contains_substring ~needle:"force of infection, per patch" out)

let test_doc_inspect_dimension () =
  let out = doc_inspect_output `Summary in
  Alcotest.(check bool) "dimension doc present in summary" true
    (contains_substring ~needle:"spatial patches under surveillance" out)

(* ── Model-level doc comments (gh#750) ──────────────────────────────────────
   A `#'` block in the file's leading comment header documents the model — what
   it is, what it is fitted to, what it branches from — rather than any one
   declaration. Without it that metadata would have nowhere to live but an
   ordinary `#` comment no tool reads. *)

let model_doc_src = {|
# an ordinary comment above the block, which the header walk must see through
#' Two-patch SEIR for cVDPV2, fitted to AFP and environmental surveillance.
#' The second prose line joins the first into one paragraph.
#' @base polio_national.camdl
#' @adds a second patch
#' @changes nothing else
#' @ref Anderson & May 1991, ch. 6

time_unit = 'days
compartments { S, I, R }
let N = S + I + R
parameters { beta : rate in [0.001,1.0]  gamma : rate in [0.01,0.5] }
transitions {
  infection : S --> I @ beta * S * I / N
  recovery  : I --> R @ gamma * I
}
init { S = 1000  I = 10 }
simulate { from = 0 'days to = 90 'days }
|}

(* The same model with the header block deleted and nothing else changed — the
   twin the IR-neutrality assertion below compares against. *)
let model_doc_stripped_src = {|
time_unit = 'days
compartments { S, I, R }
let N = S + I + R
parameters { beta : rate in [0.001,1.0]  gamma : rate in [0.01,0.5] }
transitions {
  infection : S --> I @ beta * S * I / N
  recovery  : I --> R @ gamma * I
}
init { S = 1000  I = 10 }
simulate { from = 0 'days to = 90 'days }
|}

let test_model_doc_reaches_ir () =
  let m = compile_expect_ok model_doc_src in
  match m.Ir.doc_index.Ir.di_model with
  | None -> Alcotest.fail "the file-header #' block is missing from docs.model"
  | Some (d : Ir.model_doc) ->
    let text = match d.Ir.md_text with
      | Some t -> t
      | None -> Alcotest.fail "docs.model carries no prose" in
    (* Prose lines join into one paragraph, and tags are parsed out of prose. *)
    Alcotest.(check string) "prose is present and joined, without @tag lines"
      "Two-patch SEIR for cVDPV2, fitted to AFP and environmental surveillance. \
       The second prose line joins the first into one paragraph."
      text;
    (* Every @tag (including @ref) is stored in md_tags in file order. *)
    let expected_tags = [
      ("base",    Ir.TagOne "polio_national.camdl");
      ("adds",    Ir.TagOne "a second patch");
      ("changes", Ir.TagOne "nothing else");
      ("ref",     Ir.TagOne "Anderson & May 1991, ch. 6");
    ] in
    Alcotest.(check bool) "all tags parsed in file order" true
      (d.Ir.md_tags = expected_tags)

let london_measles_doc_src = {|
#' London measles SEIR with term-time forcing and cohort entry.
#' Fitted to biweekly reported cases in London (1944-1964).
#'
#' @family he2010
#' @base none
#' @adds nothing
#' @changes nothing
#' @features term_forcing cohort_entry imports mixing_exponent gamma_noise
#' @ref He, Ionides & King 2010, J R Soc Interface 7:271-283, doi:10.1098/rsif.2009.0151
#' @ref Bjørnstad, Finkenstädt & Grenfell 2002, Ecol Monogr 72:169-184
#' @report site/modeling/he2010.qmd

time_unit = 'days
compartments { S, E, I, R }
let N = S + E + I + R
parameters {
  beta  : rate in [0.001, 5.0]
  sigma : rate in [0.05, 0.5]
  gamma : rate in [0.05, 0.5]
}
transitions {
  exposure  : S --> E @ beta * S * I / N
  onset     : E --> I @ sigma * E
  recovery  : I --> R @ gamma * I
}
init { S = 100000  E = 20  I = 20 }
simulate { from = 0 'days to = 90 'days }
|}

let test_model_doc_structured_tags_and_repeats () =
  let m = compile_expect_ok london_measles_doc_src in
  let d = match m.Ir.doc_index.Ir.di_model with
    | Some d -> d
    | None -> Alcotest.fail "missing docs.model" in
  Alcotest.(check (option string)) "first paragraph kept as prose"
    (Some "London measles SEIR with term-time forcing and cohort entry. \
           Fitted to biweekly reported cases in London (1944-1964).")
    d.Ir.md_text;
  let expected_tags = [
    ("family",   Ir.TagOne "he2010");
    ("base",     Ir.TagOne "none");
    ("adds",     Ir.TagOne "nothing");
    ("changes",  Ir.TagOne "nothing");
    ("features", Ir.TagOne "term_forcing cohort_entry imports mixing_exponent gamma_noise");
    ("ref",      Ir.TagMany [
      "He, Ionides & King 2010, J R Soc Interface 7:271-283, doi:10.1098/rsif.2009.0151";
      "Bjørnstad, Finkenstädt & Grenfell 2002, Ecol Monogr 72:169-184";
    ]);
    ("report",   Ir.TagOne "site/modeling/he2010.qmd");
  ] in
  Alcotest.(check bool) "structured tags and repeated @ref preserved in file order" true
    (d.Ir.md_tags = expected_tags);
  (* Round-trip through JSON preserves both values and exact key order. *)
  let json = Serde.model_to_string m in
  let back = match Serde.model_of_string json with
    | Ok m2 -> m2
    | Error e -> Alcotest.failf "round-trip failed: %s" e in
  Alcotest.(check bool) "tags round-trip identically in file order" true
    (back.Ir.doc_index.Ir.di_model = Some d)

let test_model_doc_absent_when_undocumented () =
  (* Absent, not an empty block: a model that documents nothing must serialize
     no `docs.model` key at all, or every undocumented golden gains noise. *)
  let m = compile_expect_ok model_doc_stripped_src in
  Alcotest.(check bool) "no docs.model on an undocumented model" true
    (m.Ir.doc_index.Ir.di_model = None);
  let json = Serde.model_to_string m in
  Alcotest.(check bool) "and nothing named `docs` is emitted" false
    (contains_substring ~needle:"\"docs\"" json)

let test_model_doc_is_ir_neutral () =
  (* The property the slot rests on: the doc rides the envelope, so the hashed
     model body is byte-identical to the undocumented twin's. If this fails,
     correcting a typo in a model header orphans every fit of that model. *)
  let documented = compile_expect_ok model_doc_src in
  let stripped   = compile_expect_ok model_doc_stripped_src in
  let body m = Yojson.Safe.to_string (Serde.model_to_json m) in
  Alcotest.(check string) "model body is byte-identical with and without the header doc"
    (body stripped) (body documented);
  (* Non-vacuous: the envelope really did differ. *)
  Alcotest.(check bool) "…while the envelope's docs did differ" true
    (documented.Ir.doc_index.Ir.di_model <> None
     && stripped.Ir.doc_index.Ir.di_model = None)

let test_model_doc_round_trips_through_json () =
  let m = compile_expect_ok model_doc_src in
  let json = Serde.model_to_string m in
  let back = match Serde.model_of_string json with
    | Ok m2 -> m2
    | Error e -> Alcotest.failf "envelope round-trip failed: %s" e in
  Alcotest.(check (option string)) "prose survives compile → IR → parse"
    (Option.bind m.Ir.doc_index.Ir.di_model (fun d -> d.Ir.md_text))
    (Option.bind back.Ir.doc_index.Ir.di_model (fun d -> d.Ir.md_text));
  Alcotest.(check bool) "tags survive compile → IR → parse in file order" true
    (Option.map (fun d -> d.Ir.md_tags) m.Ir.doc_index.Ir.di_model
     = Option.map (fun d -> d.Ir.md_tags) back.Ir.doc_index.Ir.di_model)

let test_model_doc_reaches_inspect () =
  let out = doc_inspect_output ~src:model_doc_src `Summary in
  Alcotest.(check bool) "model doc prose reaches inspect's summary" true
    (contains_substring ~needle:"Two-patch SEIR for cVDPV2" out);
  Alcotest.(check bool) "the lineage header reaches it too" true
    (contains_substring ~needle:"@base polio_national.camdl" out);
  Alcotest.(check bool) "@ref reaches it" true
    (contains_substring ~needle:"Anderson & May 1991" out)

let test_model_doc_only_in_the_header () =
  (* The rule is positional: a `#'` block at top level after a declaration has
     started documents nothing and is a hard error. It must not be silently
     absorbed as a second model doc. *)
  compile_expect_error_code ~code:"E001" ~contains:""
    {|
time_unit = 'days
compartments { S, I, R }
#' this block follows a declaration, so it documents nothing
parameters { beta : rate in [0.001,1.0] }
transitions { infection : S --> I @ beta * S }
init { S = 1000  I = 10 }
simulate { from = 0 'days to = 5 'days }
|}

let test_model_doc_tags_are_free_text_only_at_model_level () =
  (* The open tag vocabulary is confined to the header. A `@base` on a
     parameter is E111 — there the closed vocabulary earns its keep,
     because a tag on a declaration reads as if it sets something. *)
  compile_expect_error_code ~code:"E111" ~contains:"@symbol"
    {|
time_unit = 'days
compartments { S, I }
parameters {
  #' transmission rate
  #' @base something.camdl
  beta : rate
}
transitions { infection : S --> I @ beta * S }
init { S = 100 }
simulate { from = 0 'days to = 5 'days }
|}

(* compartment / transition / observation docs reach the model's envelope-level
   doc dictionary, keyed by base declaration name. *)
let test_doc_nonparam_reaches_ir () =
  let m = compile_expect_ok doc_obs_src in
  Alcotest.(check bool) "compartment doc in the dictionary" true
    (List.mem_assoc "S" m.doc_index.di_compartments);
  Alcotest.(check bool) "transition doc in the dictionary" true
    (List.mem_assoc "infection" m.doc_index.di_transitions);
  Alcotest.(check bool) "observation doc in the dictionary" true
    (List.mem_assoc "cases" m.doc_index.di_observations);
  Alcotest.(check bool) "quantity doc in the dictionary" true
    (List.mem_assoc "peak_prev" m.doc_index.di_quantities)

(* ── A statically empty restricted reduction → aggregated W202 ──────────────
   A `where` guard that selects no levels for some outer index leaves the
   reduction as `Const 0.0`, and the enclosing term folds away entirely. On the
   model below `island` is 1000 units from both mainland patches, so its
   coupling sum is empty and `infection_island` loses the coupling term, which
   without W202 would happen with no diagnostic (the aggregation defects of
   docs/dev/proposals/2026-07-31-aggregation-semantics.md §4.4).

   The warning is aggregated per source site: one `sum(...)` in the source
   produces exactly one W202 carrying "N of M instantiations", never one
   warning per unrolled stratum. *)
let empty_guard_src =
  "time_unit = 'days\n\
   compartments { S, I, R }\n\
   dimensions { patch = [north, south, island] }\n\
   stratify(by = patch)\n\
   parameters { beta : rate in [0,2]  gamma : rate in [0,1]  rho : probability in [0,1] }\n\
   tables { dist[src: patch, dst: patch] : positive = [[0.0,10.0,1000.0],[10.0,0.0,1000.0],[1000.0,1000.0,0.0]] }\n\
   let N[p in patch] = S[p] + I[p] + R[p]\n\
   transitions {\n\
   infection[p in patch] : S[p] --> I[p] @ beta * S[p] * (I[p]/N[p] + rho * sum(q in patch where dist[p,q] < 50 and q != p, I[q]/N[q]))\n\
   recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
   }\n\
   init { S[north]=990 I[north]=10 S[south]=1000 S[island]=1000 }\n\
   simulate { from = 0 'days to = 50 'days }\n"

(* Same model with `island` inside the coupling radius: every instantiation has
   a non-empty domain, so W202 must stay silent (negative control). *)
let nonempty_guard_src =
  "time_unit = 'days\n\
   compartments { S, I, R }\n\
   dimensions { patch = [north, south, island] }\n\
   stratify(by = patch)\n\
   parameters { beta : rate in [0,2]  gamma : rate in [0,1]  rho : probability in [0,1] }\n\
   tables { dist[src: patch, dst: patch] : positive = [[0.0,10.0,10.0],[10.0,0.0,10.0],[10.0,10.0,0.0]] }\n\
   let N[p in patch] = S[p] + I[p] + R[p]\n\
   transitions {\n\
   infection[p in patch] : S[p] --> I[p] @ beta * S[p] * (I[p]/N[p] + rho * sum(q in patch where dist[p,q] < 50 and q != p, I[q]/N[q]))\n\
   recovery[p in patch] : I[p] --> R[p] @ gamma * I[p]\n\
   }\n\
   init { S[north]=990 I[north]=10 S[south]=1000 S[island]=1000 }\n\
   simulate { from = 0 'days to = 50 'days }\n"

let diags_of_src ~name src =
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile_detail_result ~name src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Error e -> Alcotest.failf "model should compile (W202 is a warning): %s" e
  | Ok d -> d.ctx.diags.diags

let w202_diags src =
  List.filter (fun (dg : Diagnostics.diagnostic) -> dg.code = "W202")
    (diags_of_src ~name:"w202" src)

let test_w202_empty_guard_warns () =
  let ds = w202_diags empty_guard_src in
  Alcotest.(check int) "exactly one aggregated W202 for the one source site"
    1 (List.length ds);
  let d = List.hd ds in
  Alcotest.(check bool) "severity is Warning" true (d.severity = Diagnostics.Warning);
  Alcotest.(check bool)
    (Printf.sprintf "message counts affected instantiations, got: %s" d.message)
    true (contains_substring ~needle:"1 of 3" d.message);
  let note = Option.value ~default:"" d.detail in
  Alcotest.(check bool)
    (Printf.sprintf "note names the first affected binding, got: %s" note)
    true (contains_substring ~needle:"p = island" note)

let test_w202_empty_guard_has_loc () =
  let d = List.hd (w202_diags empty_guard_src) in
  (* The warning must point at the `sum(...)` binder, using the source
     location `ESum` carries. *)
  Alcotest.(check int) "W202 is located on the `infection` rate line" 9 d.loc.line;
  Alcotest.(check bool) "W202 carries a non-empty source file" true (d.loc.file <> "")

let test_w202_silent_when_every_domain_nonempty () =
  Alcotest.(check int) "no W202 when every instantiation selects levels"
    0 (List.length (w202_diags nonempty_guard_src))

(* ── An undeclared dimension is named as undeclared ─────────────────────────
   `dim_values` returns an `option`, so "no such dimension" and "a dimension
   with no levels" are distinct answers. A lookup that answered both with the
   same empty list would turn a typoed axis into a claim about a level:
   `C : age × aeg` indexed `C[a, child]` would report "'child' is not a level
   of dimension 'aeg'" — true, but it points at the index rather than at the
   undeclared axis that is the actual mistake. *)
let undeclared_table_dim_src =
  "time_unit = 'days\n\
   compartments { S, I, R }\n\
   dimensions { age = [child, adult] }\n\
   stratify(by = age)\n\
   parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
   tables { C[age, aeg] : positive = [[1.0,2.0],[3.0,4.0]] }\n\
   let N[a in age] = S[a] + I[a] + R[a]\n\
   transitions {\n\
   infection[a in age] : S[a] --> I[a] @ beta * C[a, child] * S[a] * I[a] / N[a]\n\
   recovery[a in age] : I[a] --> R[a] @ gamma * I[a]\n\
   }\n\
   init { S[child]=99 I[child]=1 S[adult]=100 }\n\
   simulate { from = 0 'days to = 10 'days }\n"

let test_a1_undeclared_dim_named_as_undeclared () =
  compile_expect_error_code ~code:"E263"
    ~contains:"'aeg' is not a declared dimension" undeclared_table_dim_src

(* A declared dimension with a genuine level typo must keep the level-oriented
   message — the two cases must not be collapsed in the other direction. *)
let mistyped_level_src =
  "time_unit = 'days\n\
   compartments { S, I, R }\n\
   dimensions { age = [child, adult] }\n\
   stratify(by = age)\n\
   parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
   tables { C[a: age, b: age] : positive = [[1.0,2.0],[3.0,4.0]] }\n\
   let N[a in age] = S[a] + I[a] + R[a]\n\
   transitions {\n\
   infection[a in age] : S[a] --> I[a] @ beta * C[a, chidl] * S[a] * I[a] / N[a]\n\
   recovery[a in age] : I[a] --> R[a] @ gamma * I[a]\n\
   }\n\
   init { S[child]=99 I[child]=1 S[adult]=100 }\n\
   simulate { from = 0 'days to = 10 'days }\n"

let test_a1_mistyped_level_still_level_error () =
  compile_expect_error_code ~code:"E263"
    ~contains:"'chidl' is not a level of dimension 'age'" mistyped_level_src

(* ── gh#490: the undeclared axis is diagnosed at the declaration ─────────────
   The use-site check above catches an undeclared table axis only through a
   use whose index names a level in the bad axis. A table declared over a nonexistent axis and never indexed on it
   compiled clean. The declaration is where the mistake is fully determined
   and where the span is exact, so the check belongs there and every
   downstream partial catch is redundant.

   The model below is [undeclared_table_dim_src] with the `C[a, child]` use
   removed: nothing ever indexes `C`, so without the declaration check it
   compiles with no errors and no warnings. *)
let unindexed_undeclared_table_dim_src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate in [0,2] }
    tables { C[age, aeg] : positive = [[1.0,2.0],[3.0,4.0]] }
    let N[a in age] = S[a] + I[a]
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a] * I[a] / N[a]
    }
    init { S[child]=99 I[child]=1 S[adult]=100 }
    simulate { from = 0 'days to = 10 'days }
  |}

let test_gh490_unindexed_undeclared_table_dim_is_rejected () =
  compile_expect_error_code ~code:"E263"
    ~contains:"'aeg' is not a declared dimension"
    unindexed_undeclared_table_dim_src

(* The span must be the table declaration, not `no_loc`. Every other table
   diagnostic (E202/E215/E216/E222) is unlocated, so asserting the line pins
   that this one carries `tloc` rather than inheriting that habit. The
   `tables { C : age × aeg … }` line is line 7 of the source above. *)
let test_gh490_error_is_located_at_the_table_declaration () =
  Diagnostics.json_errors_mode := true;
  let result =
    Compiler.compile ~name:"gh490_loc" unindexed_undeclared_table_dim_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E263 but compile succeeded"
  | Error e ->
    Alcotest.(check bool)
      (Printf.sprintf "E263 is located on the table declaration line, got: %s" e)
      true (contains_substring ~needle:"\"line\":7" e)

(* One mistake, one diagnostic — the rule `test_unknown_reduction_dim_reports_once`
   pins for the reduction path. With the declaration check, the model
   [undeclared_table_dim_src] (which does index `C[a, child]`) could report
   the same sentence twice: once at the declaration and once at the index.
   The index-site report
   is the redundant one, so an undeclared dimension name is reported once. *)
let test_gh490_undeclared_table_dim_reports_once () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh490_once" undeclared_table_dim_src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E263 but compile succeeded"
  | Error e ->
    let rec count_codes from acc =
      let needle = "\"code\":\"E263\"" in
      let n = String.length needle in
      if from + n > String.length e then acc
      else if String.sub e from n = needle then count_codes (from + n) (acc + 1)
      else count_codes (from + 1) acc
    in
    Alcotest.(check int)
      (Printf.sprintf "exactly one E263 for one undeclared axis, got: %s" e)
      1 (count_codes 0 0)

(* Negative control: the check must not fire on a well-formed table, including
   the unit-annotated and multi-name `read()` forms whose dim entries take the
   other constructor. Without this a check that errored unconditionally would
   satisfy every assertion above. *)
let test_gh490_declared_table_dims_still_compile () =
  ignore (compile_expect_ok {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult]  patch = [north, south] }
    stratify(by = age)
    stratify(by = patch)
    parameters { beta : rate in [0,2] }
    tables { C[a: age, b: age] : positive = [[1.0,2.0],[3.0,4.0]]
             dur[patch] : duration 'days = [3.0, 5.0] }
    transitions {
      infection[a in age, p in patch] : S[a,p] --> I[a,p]
        @ beta * S[a,p] * C[a, child] / dur[p]
    }
    init { S[a in age, p in patch] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |})

(* ── gh#491: a forcing over an undeclared time_dim ──────────────────────────
   `table_backed_knots` builds one knot per level of `time_dim` via
   [dim_levels_or_empty]. An axis absent from the registry has no levels, so
   the fold yielded zero knots and the model compiled clean — an
   `Interpolated { times: [], values: [] }` that the Rust loader rejects
   (`compiled_model.rs`, `interpolated_empty_knots_rejected`, gh#308) with an
   unlocated runtime error. The E229 family does fire when the axis is
   declared but mismatched; the hole was specific to the axis being absent
   entirely, because then the table's dim list and the `time_dim` agree with
   each other and both resolve to nothing.

   The gh#490 declaration check rejects the table carrying the phantom axis,
   so that is the E263 asserted here; the case is pinned separately because
   the deferred-to-runtime shape is the part worth keeping a test on. *)
let undeclared_time_dim_forcing_src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { patch = [north, south] }
    stratify(by = patch)
    parameters { gamma : rate in [0,1] }
    tables { temp_data[patch, week] : real 'ratio = [[1.0,2.0,3.0],[4.0,5.0,6.0]] }
    forcing {
      temperature[p in patch] : interpolated 'ratio {
        table    = temp_data
        time_dim = week
        method   = linear
      }
    }
    transitions {
      recovery[p in patch] : I[p] --> S[p] @ gamma * I[p] * temperature[p]
    }
    init { S[north]=99 I[north]=1 S[south]=100 }
    simulate { from = 0 'days to = 10 'days }
  |}

let test_gh491_undeclared_time_dim_is_rejected_at_compile_time () =
  compile_expect_error_code ~code:"E263"
    ~contains:"'week' is not a declared dimension"
    undeclared_time_dim_forcing_src

(* The matching negative control is `test_gh345_table_backed_forcing` above: a
   declared `time_dim` must still lower to a real knot series (it asserts the
   times and per-stratum values), so a fix that rejected table-backed forcings
   wholesale would fail there rather than pass silently here. It is not
   duplicated with inline levels because a `time_dim` level must be numeric,
   and inline dimension levels are identifiers — the numeric case only reaches
   the registry through `read(..., column = ...)`. *)

(* ── gh#493: E287's hint must suggest something that compiles ────────────────
   The E287 message (a partial index has no defined cell) is correct and well
   located. The hint was wrong three ways, on a 3-axis compartment indexed once:

     = hint: index all dimensions (e.g. `I[age, patch, risk]`), or marginalize
             a dimension explicitly with `sum(s in age, I[age, s])`

   1. `I[age, patch, risk]` puts dimension names where levels or bound index
      variables belong. Written literally it gives
      `E263: 'age' is not a level of dimension 'age'`.
   2. `sum(s in age, …)` marginalizes `age` — the one axis the user did index.
      The dropped axes are `patch` and `risk`.
   3. `I[age, s]` gives 2 indices for a 3-axis compartment, so even after
      fixing (1) the suggested body re-triggers E287.

   A hint whose suggestions do not compile is worse than no hint, so the test
   does not assert on wording: it extracts both backticked forms from the
   emitted hint, splices each into the rate, and requires the result to
   compile. That is the property; the wording is free to change. *)
let e287_model ~body = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult]  patch = [north, south]  risk = [lo, hi] }
    stratify(by = age)
    stratify(by = patch)
    stratify(by = risk)
    parameters { beta : rate in [0,2] }
    transitions {
      infection[a in age, p in patch, r in risk] : S[a,p,r] --> I[a,p,r] @ beta * S[a,p,r] * (%s)
    }
    init { S[child,north,lo]=99 I[child,north,lo]=1 }
    simulate { from = 0 'days to = 10 'days }
  |} body

(* Pull the `hint` of the first diagnostic carrying [code] out of the
   --json-errors payload. *)
let hint_of_code ~code payload =
  match Yojson.Safe.from_string payload with
  | `List ds ->
    List.find_map (fun d ->
      match d with
      | `Assoc fields ->
        (match List.assoc_opt "code" fields, List.assoc_opt "hint" fields with
         | Some (`String c), Some (`String h) when c = code -> Some h
         | _ -> None)
      | _ -> None) ds
  | _ -> None

(* Every `…`-delimited span in [s], in order. *)
let backticked s =
  let n = String.length s in
  let rec go i acc =
    if i >= n then List.rev acc
    else if s.[i] <> '`' then go (i + 1) acc
    else
      match String.index_from_opt s (i + 1) '`' with
      | None   -> List.rev acc
      | Some j -> go (j + 1) (String.sub s (i + 1) (j - i - 1) :: acc)
  in go 0 []

let e287_hint_forms () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh493" (e287_model ~body:"I[a]") in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E287 but compile succeeded"
  | Error e ->
    (match hint_of_code ~code:"E287" e with
     | None   -> Alcotest.failf "no E287 hint in payload: %s" e
     | Some h -> (h, backticked h))

let test_gh493_e287_hint_suggestions_compile () =
  let (h, forms) = e287_hint_forms () in
  if List.length forms < 2 then
    Alcotest.failf "expected two suggested forms in the hint, got %d: %s"
      (List.length forms) h;
  List.iteri (fun i form ->
    match Compiler.compile ~name:"gh493_form" (e287_model ~body:form) with
    | Ok _    -> ()
    | Error err ->
      Alcotest.failf "suggested form %d (`%s`) does not compile: %s" i form err)
    (List.filteri (fun i _ -> i < 2) forms)

(* Defect 2 specifically: the marginalize suggestion must bind a dropped axis.
   Binding `age` re-drops the axis the user got right, so the suggestion is
   wrong even where it compiles. *)
let test_gh493_marginalize_names_a_dropped_axis () =
  let (h, forms) = e287_hint_forms () in
  let sum_form = List.find_opt (fun f -> contains_substring ~needle:"sum(" f) forms in
  match sum_form with
  | None -> Alcotest.failf "no `sum(...)` suggestion in the hint: %s" h
  | Some f ->
    Alcotest.(check bool)
      (Printf.sprintf "marginalizes a dropped axis, not `age`: %s" f)
      true (contains_substring ~needle:"in patch" f
            || contains_substring ~needle:"in risk" f);
    Alcotest.(check bool)
      (Printf.sprintf "does not marginalize the indexed axis `age`: %s" f)
      false (contains_substring ~needle:"in age" f)

(* Defect 1: a dimension name must not appear where a level or a bound index
   variable belongs. `I[age, patch, risk]` is the exact string the old hint
   emitted. *)
let test_gh493_hint_does_not_put_dim_names_in_level_slots () =
  let (h, _) = e287_hint_forms () in
  Alcotest.(check bool)
    (Printf.sprintf "hint does not suggest `I[age, patch, risk]`: %s" h)
    false (contains_substring ~needle:"I[age, patch, risk]" h)

(* The enclosing transition already binds `p in patch` and `r in risk`, so the
   index-all form the user actually wants is `I[a, p, r]` — the hint fills the
   missing axes from the binders in scope rather than from `<placeholder>`s. *)
let test_gh493_hint_reuses_enclosing_binders () =
  let (h, _) = e287_hint_forms () in
  Alcotest.(check bool)
    (Printf.sprintf "hint offers `I[a, p, r]`: %s" h)
    true (contains_substring ~needle:"I[a, p, r]" h)

(* With no binder in scope for the dropped axes there is nothing to reuse, so
   the hint must fall back to a named placeholder rather than to a wrong
   guess. `let` at top level has no enclosing index. *)
let test_gh493_hint_falls_back_to_placeholders () =
  let src = {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult]  patch = [north, south] }
    stratify(by = age)
    stratify(by = patch)
    parameters { beta : rate in [0,2] }
    let partial = I[child]
    transitions {
      infection[a in age, p in patch] : S[a,p] --> I[a,p] @ beta * S[a,p] * partial
    }
    init { S[child,north]=99 I[child,north]=1 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"gh493_ph" src in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> Alcotest.fail "expected E287 but compile succeeded"
  | Error e ->
    (match hint_of_code ~code:"E287" e with
     | None -> Alcotest.failf "no E287 hint in payload: %s" e
     | Some h ->
       Alcotest.(check bool)
         (Printf.sprintf "hint names the missing axis as a placeholder: %s" h)
         true (contains_substring ~needle:"<patch>" h))

(* ── A flat multi-binder `sum` is sugar for the nested form ──────────────────
   `sum(a in age, p in patch, e)` must produce exactly what
   `sum(a in age, sum(p in patch, e))` produces — same IR, byte for byte. The
   claim is checked on serialized IR rather than by eyeballing a rate, because
   the two spellings differ only in parse and any divergence would be a silent
   one (a reassociated fold order, a dropped guard, a binder resolved in the
   wrong env).

   Guards are the case that matters. Few `sum`s in the model corpus carry a
   `where`, so an unguarded-only suite would pass while the sugar claim was
   false for every guarded flat sum. Each arity below therefore comes in a
   guarded variant, including one whose inner guard references the outer binder
   (`q != p`) — the case that only works if the flat form nests its binders in
   source order and resolves each guard with the enclosing binder in scope. *)
let sum_model ~body =
  Printf.sprintf
    "time_unit = 'days\n\
     compartments { S, I, R }\n\
     dimensions { age = [child, adult]  patch = [north, south] }\n\
     stratify(by = age)\n\
     stratify(by = patch)\n\
     parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
     tables { C[a: age, b: age] : positive = [[12.0,4.0],[4.0,8.0]]\n\
              dist[src: patch, dst: patch] : positive = [[0.0,10.0],[10.0,0.0]] }\n\
     let N[a in age, p in patch] = S[a,p] + I[a,p] + R[a,p]\n\
     let TOT = S + I + R\n\
     transitions {\n\
     infection[a in age, p in patch] : S[a,p] --> I[a,p] @ beta * S[a,p] * (%s)\n\
     recovery[a in age, p in patch] : I[a,p] --> R[a,p] @ gamma * I[a,p]\n\
     }\n\
     init { S[child,north]=99 I[child,north]=1 S[adult,north]=100\n\
            S[child,south]=100 S[adult,south]=100 }\n\
     simulate { from = 0 'days to = 10 'days }\n"
    body

(* One fixed model name for every spelling: `Ir.name` is derived from it, so
   two names would show up as a diff and mask (or fake) a real one. *)
let ir_json_of src =
  match Compiler.compile ~name:"sum_sugar" src with
  | Ok m -> Yojson.Safe.to_string (Serde.model_to_json m)
  | Error e -> Alcotest.failf "model should compile: %s\n--- source ---\n%s" e src

(* (label, flat spelling, nested spelling) *)
let flat_vs_nested_cases = [
  "two binders, unguarded",
  "sum(b in age, q in patch, C[a,b] * I[b,q] / N[b,q])",
  "sum(b in age, sum(q in patch, C[a,b] * I[b,q] / N[b,q]))";

  "two binders, guard on the FIRST",
  "sum(b in age where b != a, q in patch, C[a,b] * I[b,q] / N[b,q])",
  "sum(b in age where b != a, sum(q in patch, C[a,b] * I[b,q] / N[b,q]))";

  "two binders, guard on the SECOND referencing the outer binder",
  "sum(b in age, q in patch where q != p, C[a,b] * I[b,q] / N[b,q])",
  "sum(b in age, sum(q in patch where q != p, C[a,b] * I[b,q] / N[b,q]))";

  "two binders, a guard on EACH",
  "sum(b in age where b != a, q in patch where dist[p,q] < 50, \
   C[a,b] * I[b,q] / N[b,q])",
  "sum(b in age where b != a, sum(q in patch where dist[p,q] < 50, \
   C[a,b] * I[b,q] / N[b,q]))";
]

let test_c2_flat_equals_nested () =
  List.iter (fun (label, flat, nested) ->
    let a = ir_json_of (sum_model ~body:flat) in
    let b = ir_json_of (sum_model ~body:nested) in
    if a <> b then
      Alcotest.failf
        "flat and nested lowering differ for %s\n  flat:   %s\n  nested: %s"
        label flat nested
  ) flat_vs_nested_cases

(* Non-vacuity: the comparison must be able to fail. Two sums that genuinely
   differ (a guard present vs absent) must not compare equal, or the four
   assertions above would pass for the wrong reason. *)
let test_c2_identity_check_is_not_vacuous () =
  let guarded   = ir_json_of
    (sum_model ~body:"sum(b in age, q in patch where q != p, I[b,q] / N[b,q])") in
  let unguarded = ir_json_of
    (sum_model ~body:"sum(b in age, q in patch, I[b,q] / N[b,q])") in
  Alcotest.(check bool) "a dropped guard would be visible in the IR"
    true (guarded <> unguarded)

(* docs/dev/proposals/2026-07-31-aggregation-semantics.md §5.4: the no-binder
   form needs no separate production — it is the
   one-element list whose single element is the body, so it evaluates to the
   body, and a bare family name already means the total across all strata. *)
let test_c2_sum_of_family_equals_bare_name () =
  let summed = ir_json_of (sum_model ~body:"sum(I) / TOT") in
  let bare   = ir_json_of (sum_model ~body:"I / TOT") in
  Alcotest.(check bool) "sum(family) is the bare family name" true (summed = bare);
  (* §5.4: `sum(S + I)` is the total of S plus the total of I — redundant,
     and accepted. *)
  let summed_add = ir_json_of (sum_model ~body:"sum(S + I) / TOT") in
  let bare_add   = ir_json_of (sum_model ~body:"(S + I) / TOT") in
  Alcotest.(check bool) "sum(S + I) is (S + I)" true (summed_add = bare_add)

let test_c2_sum_without_body_is_named_error () =
  compile_expect_error_code ~code:"E114" ~contains:"needs a body"
    (sum_model ~body:"sum(b in age, q in patch)")

let test_c2_sum_body_before_binder_is_named_error () =
  compile_expect_error_code ~code:"E114" ~contains:"binders first"
    (sum_model ~body:"sum(I[a,p], q in patch)")

(* ── gh#492: a `let` defined in terms of itself ─────────────────────────────
   `resolve_ident_name` inlines a `let` body by name lookup, and the EIndex arm
   does the same for the indexed form. Neither carried a visiting set, so
   `let a = a + 1.0` recursed without bound: `camdlc` spun until killed, with
   zero bytes on stdout and stderr. Under a CPU cap:

     $ ( ulimit -t 10; camdlc check d4_recursive_let.camdl > out 2> err )
     exit=152                    # 128 + 24 = SIGXCPU
     $ wc -c out err
     0 out
     0 err

   No diagnostic, no partial output, no indication of what went wrong — a user
   hits this as "camdlc hung", which is the worst failure shape available for a
   one-token typo.

   Every case here is compiled under an alarm, because the claim is that the
   compiler terminates. Asserting only the message would let a regression wedge
   the test runner rather than fail it. *)
let expect_bounded_error ~code ~contains ~name src =
  match compile_bounded ~name src with
  | None -> Alcotest.failf "compile did not terminate (gh#492 regression): %s" name
  | Some (Ok _) -> Alcotest.failf "expected %s but compile succeeded" code
  | Some (Error e) ->
    if not (contains_substring ~needle:code e) then
      Alcotest.failf "expected error code %s, got: %s" code e;
    if not (contains_substring ~needle:contains e) then
      Alcotest.failf "expected error to contain %S, got: %s" contains e

let recursive_let_model ~lets ~rate = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I }
    parameters { beta : rate in [0,2] }
    %s
    transitions {
      infection : S --> I @ beta * S * (%s)
    }
    init { S = 99 I = 1 }
    simulate { from = 0 'days to = 10 'days }
  |} lets rate

let test_gh492_self_recursive_let_terminates_with_a_diagnostic () =
  Diagnostics.json_errors_mode := true;
  let r = expect_bounded_error ~code:"E201" ~contains:"'a' is defined in terms of itself"
    ~name:"gh492_self" (recursive_let_model ~lets:"let a = a + 1.0" ~rate:"a") in
  Diagnostics.json_errors_mode := false;
  r

(* The mutual case is the one that makes the cycle worth naming: reporting only
   the entry point would leave the reader to find the other half themselves. *)
let test_gh492_mutual_recursion_names_the_full_cycle () =
  Diagnostics.json_errors_mode := true;
  let r = expect_bounded_error ~code:"E201" ~contains:"a -> b -> a"
    ~name:"gh492_mutual"
    (recursive_let_model ~lets:"let a = b + 1.0\n    let b = a + 1.0" ~rate:"a") in
  Diagnostics.json_errors_mode := false;
  r

(* The indexed inline path is a separate site (`resolve_expr`'s EIndex arm, not
   `resolve_ident_name`), so it needs its own case or half the bug survives. *)
let test_gh492_indexed_self_recursive_let_terminates () =
  Diagnostics.json_errors_mode := true;
  let r = expect_bounded_error ~code:"E201" ~contains:"'N' is defined in terms of itself"
    ~name:"gh492_indexed" {|
    time_unit = 'days
    compartments { S, I }
    dimensions { patch = [north, south] }
    stratify(by = patch)
    parameters { beta : rate in [0,2] }
    let N[p in patch] = N[p] + 1.0
    transitions {
      infection[p in patch] : S[p] --> I[p] @ beta * S[p] * N[p]
    }
    init { S[north] = 99  I[north] = 1  S[south] = 100 }
    simulate { from = 0 'days to = 10 'days }
  |} in
  Diagnostics.json_errors_mode := false;
  r

(* Negative control: a legitimate `let` chain is a DAG, not a cycle, and must
   still inline. Without this a check that rejected any let-to-let reference
   would satisfy every case above. *)
let test_gh492_let_chain_still_compiles () =
  match compile_bounded ~name:"gh492_dag"
          (recursive_let_model
             ~lets:"let x = 2.0\n    let y = x + 1.0\n    let z = y + x" ~rate:"z") with
  | None -> Alcotest.fail "a legitimate let chain did not terminate"
  | Some (Error e) -> Alcotest.failf "a legitimate let chain should compile: %s" e
  | Some (Ok _) -> ()

(* A let that references itself only through an INDEX position (`C[a]` where the
   index names the let) is not a body cycle; pinned so the walk does not
   over-reach into index items and reject a legal model. *)
let test_gh492_self_reference_in_index_position_is_not_a_cycle () =
  match compile_bounded ~name:"gh492_idx_pos" {|
    time_unit = 'days
    compartments { S, I }
    dimensions { age = [child, adult] }
    stratify(by = age)
    parameters { beta : rate in [0,2] }
    tables { C[a: age, b: age] : positive = [[1.0,2.0],[3.0,4.0]] }
    let N[a in age] = S[a] + I[a]
    transitions {
      infection[a in age] : S[a] --> I[a] @ beta * S[a] * C[a, child] / N[a]
    }
    init { S[child]=99 I[child]=1 S[adult]=100 }
    simulate { from = 0 'days to = 10 'days }
  |} with
  | None -> Alcotest.fail "compile did not terminate"
  | Some (Error e) -> Alcotest.failf "should compile: %s" e
  | Some (Ok _) -> ()

(* ── An empty index list on the compartment read path is E204 ───────────────
   Accepting `I[]` as bare `I` would be loose semantics: the brackets look like
   they select something and select nothing, so a half-finished edit (`I[` …
   `]` with the index deleted) would read as a stratum reference and silently
   mean the total.

   Scoped to the compartment read path, because the sibling constructs reject
   it with their own codes — those are pinned below so this check cannot
   quietly take them over. *)
let empty_index_model ~body =
  Printf.sprintf
    "time_unit = 'days\n\
     compartments { S, I, R }\n\
     dimensions { age = [child, adult] }\n\
     stratify(by = age)\n\
     parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
     tables { C[a: age, b: age] : positive = [[12.0,4.0],[4.0,8.0]] }\n\
     let N[a in age] = S[a] + I[a] + R[a]\n\
     transitions {\n\
     infection[a in age] : S[a] --> I[a] @ %s\n\
     recovery[a in age] : I[a] --> R[a] @ gamma * I[a]\n\
     }\n\
     init { S[child]=99 I[child]=1 S[adult]=100 }\n\
     simulate { from = 0 'days to = 10 'days }\n"
    body

let test_a4_empty_index_on_compartment_rejected () =
  compile_expect_error_code ~code:"E204" ~contains:"'I[]' has an empty index list"
    (empty_index_model ~body:"beta * S[a] * I[] / N[a]")

let test_a4_hint_names_both_replacements () =
  (* The diagnostic is the migration, so it must name what to write instead:
     the total, and a stratum reference. *)
  compile_expect_error_code ~code:"E204" ~contains:"write `I`"
    (empty_index_model ~body:"beta * S[a] * I[] / N[a]")

(* An unstratified compartment is the same mistake, not a special case. *)
let test_a4_empty_index_on_unstratified_compartment_rejected () =
  compile_expect_error_code ~code:"E204" ~contains:"empty index list"
    ("time_unit = 'days\n\
      compartments { S, I, R }\n\
      let N = S + I + R\n\
      parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
      transitions {\n\
      infection : S --> I @ beta * S * I[] / N\n\
      recovery : I --> R @ gamma * I\n\
      }\n\
      init { S=99 I=1 }\n\
      simulate { from = 0 'days to = 10 'days }\n")

(* The siblings keep their own codes (E299 for an indexed parameter, E202 for a
   table); E204 must not widen into them. *)
let test_a4_sibling_empty_index_codes_unchanged () =
  compile_expect_error_code ~code:"E299" ~contains:"rho"
    ("time_unit = 'days\n\
      compartments { S, I, R }\n\
      dimensions { age = [child, adult] }\n\
      stratify(by = age)\n\
      parameters { beta : rate in [0,2]  gamma : rate in [0,1]\n\
                   rho[age] : probability in [0,1] }\n\
      let N[a in age] = S[a] + I[a] + R[a]\n\
      transitions {\n\
      infection[a in age] : S[a] --> I[a] @ beta * rho[] * S[a] * I[a] / N[a]\n\
      recovery[a in age] : I[a] --> R[a] @ gamma * I[a]\n\
      }\n\
      init { S[child]=99 I[child]=1 S[adult]=100 }\n\
      simulate { from = 0 'days to = 10 'days }\n");
  compile_expect_error_code ~code:"E202" ~contains:"table 'C'"
    (empty_index_model ~body:"beta * C[] * S[a] * I[a] / N[a]")

(* ── A bare reference to an indexed `let`, diagnosed at the use site ─────────
   `let N[a in age] = S[a] + I[a] + R[a]` referenced as bare `N` would inline
   the body with nothing bound for `a`, so `I[a]` would mangle to `I_a` and the
   user would get, on the `let` line rather than at the use:

     error[E100]: undeclared name 'I_a'
     error[E100]: undeclared name 'R_a'

   Two errors, neither naming the actual mistake, both naming identifiers the
   user never wrote, and the caret pointing at a `let` that is correct.

   An undeclared dimension in a binder (`[a in aeg]`) produces the same
   mangled-name symptom from a different trigger and a different site, and is
   checked separately. *)
let bare_indexed_let_model ~decl ~use =
  Printf.sprintf
    "time_unit = 'days\n\
     compartments { S, I, R }\n\
     dimensions { age = [child, adult] }\n\
     stratify(by = age)\n\
     parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
     %s\n\
     transitions {\n\
     infection[a in age] : S[a] --> I[a] @ beta * S[a] * I[a] / %s\n\
     recovery[a in age] : I[a] --> R[a] @ gamma * I[a]\n\
     }\n\
     init { S[child]=99 I[child]=1 S[adult]=100 }\n\
     simulate { from = 0 'days to = 10 'days }\n"
    decl use

let a6_indexed_let_src =
  bare_indexed_let_model
    ~decl:"let N[a in age] = S[a] + I[a] + R[a]" ~use:"N"

let test_a6_bare_indexed_let_names_the_let () =
  compile_expect_error_code ~code:"E299" ~contains:"'N'" a6_indexed_let_src

let test_a6_bare_indexed_let_says_it_needs_an_index () =
  compile_expect_error_code ~code:"E299" ~contains:"but was given 0"
    a6_indexed_let_src

(* The location is the point: the mangled-name E100s would land on the `let`
   line (6); the diagnostic must land on the use (8). *)
let test_a6_diagnostic_is_at_the_use_site () =
  (* Count what the user sees. The transition expands to one instantiation per
     age level, so the raw diagnostic list holds one E299 per instantiation;
     `Diagnostics`' sort_uniq collapses them on (file, line, code, message) in
     the rendered and JSON payloads. Asserting on the raw list would pin the
     instantiation count, which is not the contract. *)
  Diagnostics.json_errors_mode := true;
  let payload = match Compiler.compile ~name:"a6" a6_indexed_let_src with
    | Ok _ -> Alcotest.fail "a bare indexed `let` must not compile"
    | Error e -> e in
  Diagnostics.json_errors_mode := false;
  Alcotest.(check int) "exactly one E299 reaches the user for the one bare reference"
    1 (count_substring ~needle:"\"code\":\"E299\"" payload);
  Alcotest.(check bool)
    (Printf.sprintf "located at the USE (line 8), not the `let` (line 6): %s" payload)
    true (contains_substring ~needle:"\"line\":8" payload);
  (* and no mangled-name E100 appears in the raw list either *)
  let ds = Compiler.collect_diagnostics ~name:"a6" a6_indexed_let_src in
  let mangled =
    List.filter (fun (dg : Diagnostics.diagnostic) ->
      dg.code = "E100"
      && (contains_substring ~needle:"I_a" dg.message
          || contains_substring ~needle:"R_a" dg.message
          || contains_substring ~needle:"S_a" dg.message)) ds in
  Alcotest.(check int) "no E100 naming a mangled identifier the user never wrote"
    0 (List.length mangled)

(* A shaped `let` is the same mistake through a different branch. *)
let test_a6_bare_shaped_let_rejected () =
  compile_expect_error_code ~code:"E299" ~contains:"'W'"
    (bare_indexed_let_model
       ~decl:"let W : age = [1.0, 2.0]\n     let N[a in age] = S[a] + I[a] + R[a]"
       ~use:"(N[a] * W)")

(* The case that matters. When the body does not mention its own binder, no
   name gets mangled, so without the use-site check there is no error at all:
   the binder is silently ignored and the body inlined, and a model that asked
   for a per-stratum value quietly gets one shared value. *)
let a6_silent_src =
  bare_indexed_let_model
    ~decl:"let scale[a in age] = 1000.0\n     \
           let N[a in age] = S[a] + I[a] + R[a]"
    ~use:"(N[a] * scale)"

let test_a6_silently_dropped_binder_now_errors () =
  compile_expect_error_code ~code:"E299" ~contains:"'scale'" a6_silent_src

(* Positive controls: a correctly indexed reference, and an unindexed `let`
   referenced bare, must both keep working. *)
let test_a6_positive_controls () =
  ignore (compile_expect_ok
    (bare_indexed_let_model
       ~decl:"let N[a in age] = S[a] + I[a] + R[a]" ~use:"N[a]"));
  ignore (compile_expect_ok
    (bare_indexed_let_model ~decl:"let N = S + I + R" ~use:"N"))

(* ── A reduction binder the reduction never uses is E334 ─────────────────────
   `sum(a in age, I)` evaluates the body once per level of `age` and adds the
   results — but the body does not depend on `a`, so it is |age| copies of the
   same term. On a two-level dimension that is exactly a silent doubling
   (docs/dev/proposals/2026-07-31-aggregation-semantics.md §4.4).

   "Uses" means the guard or the body. A binder used only in the guard is a
   real idiom — `sum(q in patch where dist[p,q] < 50 and q != p, 1.0)` counts
   in-radius neighbours — so it must keep compiling. *)
let reduction_binder_model ~body =
  Printf.sprintf
    "time_unit = 'days\n\
     compartments { S, I, R }\n\
     dimensions { age = [child, adult]  patch = [north, south] }\n\
     stratify(by = age)\n\
     stratify(by = patch)\n\
     parameters { beta : rate in [0,2]  gamma : rate in [0,1] }\n\
     tables { dist[src: patch, dst: patch] : positive = [[0.0,10.0],[10.0,0.0]] }\n\
     let N[a in age, p in patch] = S[a,p] + I[a,p] + R[a,p]\n\
     transitions {\n\
     infection[a in age, p in patch] : S[a,p] --> I[a,p] @ beta * S[a,p] * (%s)\n\
     recovery[a in age, p in patch] : I[a,p] --> R[a,p] @ gamma * I[a,p]\n\
     }\n\
     init { S[child,north]=99 I[child,north]=1 S[adult,north]=100\n\
            S[child,south]=100 S[adult,south]=100 }\n\
     simulate { from = 0 'days to = 10 'days }\n"
    body

let test_a5_unused_binder_rejected () =
  compile_expect_error_code ~code:"E334" ~contains:"'b'"
    (reduction_binder_model ~body:"sum(b in age, I[a,p] / N[a,p])")

let test_a5_message_says_the_reduction_multiplies () =
  (* The diagnostic has to explain the consequence — that the term is silently
     multiplied by the level count — or it reads as pedantry about an unused
     variable. *)
  compile_expect_error_code ~code:"E334" ~contains:"2 identical"
    (reduction_binder_model ~body:"sum(b in age, I[a,p] / N[a,p])")

(* §4.4's exact case: a bare family inside a sum over a dimension it carries. *)
let test_a5_section_4_4_case_rejected () =
  compile_expect_error_code ~code:"E334" ~contains:"'b'"
    (reduction_binder_model ~body:"sum(b in age, I / N[a,p])")

(* Positive control 1 — the binder is used only by the `where` predicate. This
   is a neighbour count, not a mistake, and must keep compiling. *)
let test_a5_guard_only_use_is_legal () =
  ignore (compile_expect_ok
    (reduction_binder_model
       ~body:"(I[a,p] / N[a,p]) \
              * sum(q in patch where dist[p,q] < 50 and q != p, 1.0)"))

(* Positive control 2 — nested sums, each binder used by the inner body. *)
let test_a5_nested_binders_both_used () =
  ignore (compile_expect_ok
    (reduction_binder_model
       ~body:"sum(b in age, sum(q in patch, I[b,q] / N[b,q]))"))

(* A shadowing binder keeps its own diagnostic, E283, and must not be rerouted
   to E334. *)
let test_a5_shadowed_binder_still_e283 () =
  compile_expect_error_code ~code:"E283" ~contains:"shadows"
    (reduction_binder_model ~body:"sum(a in age, sum(a in age, I[a,p] / N[a,p]))")

(* -- gh#833: `covers`, and the window columns ----------------------------- *)

(* One incidence stream + one prevalence stream are both reachable through
   this shell; [obs] is spliced verbatim into `observations { }`. *)
let covers_model_with obs = Printf.sprintf {|
time_unit = 'days
compartments { S, I }
let N = S + I
parameters { beta : rate  N0 : count  I0 : count }
observations {
%s
}
transitions { infection : S --> I @ beta * S * I / N }
init { S = N0 - I0  I = I0 }
simulate { from = 0 'days  to = 10 'days }
|} obs

let cases_stream extra = Printf.sprintf {|  cases {
    columns       { time : time, cases : count }
%s    projected     = incidence(infection)
    emit_schedule = every 1 'days
    cases         ~ poisson(rate = projected)
  }|} extra

(* gh#1206: an observation stream whose projection line is [proj_lines]
   (one or more `key = expr` lines). Any key used to be taken as
   `projected`, and a second line silently replaced the first. *)
let obs_key_stream proj_lines = Printf.sprintf {|  cases {
    columns       { time : time, cases : count }
    covers        = day(time)
%s
    emit_schedule = every 1 'days
    cases         ~ poisson(rate = projected)
  }|} proj_lines

let test_obs_unknown_projection_key_is_e121 () =
  compile_expect_error_code ~code:"E121" ~contains:"projected"
    (covers_model_with (obs_key_stream "    foo = incidence(infection)"))

let test_obs_misspelled_projected_is_e121_located () =
  let src = covers_model_with (obs_key_stream "    projeted = incidence(infection)") in
  compile_expect_error_code ~code:"E121" ~contains:"projeted" src;
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile ~name:"test_err" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Ok _ -> Alcotest.fail "expected E121"
  | Error e ->
    let lines = String.split_on_char '\n' src in
    let rec find i = function
      | [] -> None
      | l :: rest -> if contains_substring ~needle:"projeted" l then Some i
                     else find (i + 1) rest in
    Alcotest.(check (option int)) "E121 on the misspelled line"
      (find 1 lines) (line_of_code ~code:"E121" e)

let test_obs_duplicate_projected_is_e122 () =
  compile_expect_error_code ~code:"E122" ~contains:"projected"
    (covers_model_with (obs_key_stream
      "    projected = incidence(infection)\n    projected = I"))

let test_obs_duplicate_emit_schedule_is_e122 () =
  compile_expect_error_code ~code:"E122" ~contains:"emit_schedule"
    (covers_model_with (obs_key_stream
      "    projected = incidence(infection)\n    emit_schedule = every 7 'days"))

(* A stream with one extra [line] after its usual entries, for E122 on the
   keys [obs_key_stream] does not vary. *)
let obs_stream_with_extra extra = Printf.sprintf {|  cases {
    columns       { time : time, cases : count }
    covers        = day(time)
    projected     = incidence(infection)
    emit_schedule = every 1 'days
    cases         ~ poisson(rate = projected)
%s
  }|} extra

let test_obs_duplicate_columns_is_e122 () =
  compile_expect_error_code ~code:"E122" ~contains:"`columns` twice"
    (covers_model_with (obs_stream_with_extra
      "    columns { time : time, cases : count }"))

let test_obs_duplicate_covers_is_e122 () =
  compile_expect_error_code ~code:"E122" ~contains:"`covers` twice"
    (covers_model_with (obs_stream_with_extra "    covers = day(time)"))

let test_obs_duplicate_measurement_is_e122 () =
  compile_expect_error_code ~code:"E122" ~contains:"measurement line twice"
    (covers_model_with (obs_stream_with_extra
      "    cases ~ poisson(rate = 2 * projected)"))

(* E121's fix-it renames the key to `projected` only when the block has no
   `projected` line: beside one, the rename would produce E122, so the
   diagnostic names the accepted keys instead. *)
let e121_payload src =
  Diagnostics.json_errors_mode := true;
  let r = Compiler.compile ~name:"test_err" src in
  Diagnostics.json_errors_mode := false;
  match r with
  | Ok _ -> Alcotest.fail "expected E121"
  | Error e -> e

let test_obs_e121_no_rename_beside_projected () =
  let src = covers_model_with (obs_stream_with_extra
    "    cover = day(time)") in
  let e = e121_payload src in
  Alcotest.(check bool) "E121 reported" true
    (contains_substring ~needle:"\"code\":\"E121\"" e);
  Alcotest.(check bool) "no rename to `projected` offered" false
    (contains_substring ~needle:"\"replacement\":\"projected\"" e
     || contains_substring ~needle:"rename `cover` to `projected`" e);
  Alcotest.(check bool) "names the accepted keys" true
    (contains_substring ~needle:"`covers = ...`" e)

let test_obs_e121_rename_when_no_projected () =
  let e = e121_payload
      (covers_model_with (obs_key_stream "    projeted = incidence(infection)")) in
  Alcotest.(check bool) "fix-it renames to `projected`" true
    (contains_substring ~needle:"\"replacement\":\"projected\"" e)

let test_obs_projected_key_compiles () =
  ignore (compile_expect_ok
    (covers_model_with (obs_key_stream "    projected = incidence(infection)")))

(* The declared period of the model's single observation stream. *)
let covers_of (m : Ir.model) =
  match m.Ir.observations with
  | [o] -> o.Ir.covers
  | os  -> Alcotest.failf "expected exactly one stream, got %d" (List.length os)

let test_covers_day_lowers_to_a_one_day_span () =
  let m = compile_expect_ok
    (covers_model_with (cases_stream "    covers        = day(time)\n")) in
  (* `day` is sugar: it lowers to the same offset-anchored form as
     `starting_on(time, 1 'days)`, with no separate IR variant. *)
  match covers_of m with
  | Some (Ir.CoversFrom (offset, d)) ->
    Alcotest.(check (float 1e-12)) "opens at the label" 0.0 offset;
    Alcotest.(check (float 1e-12)) "one day on a 'days axis" 1.0 d
  | _ -> Alcotest.fail "day(time) did not lower to a start-anchored period"

let test_covers_ending_on_opens_before_the_label () =
  (* "week ending D" includes D, so the period closes one day after the label
     and opens seven days before that close -- the off-by-one the named form
     exists to hide. *)
  let m = compile_expect_ok
    (covers_model_with
       (cases_stream "    covers        = ending_on(time, 7 'days)\n")) in
  match covers_of m with
  | Some (Ir.CoversUntil (offset, d)) ->
    Alcotest.(check (float 1e-12)) "closes one day after the label" 1.0 offset;
    Alcotest.(check (float 1e-12)) "seven days wide" 7.0 d
  | _ -> Alcotest.fail "ending_on did not lower to a stop-anchored period"

let test_covers_closing_at_closes_at_the_label () =
  (* `closing_at` excludes the labelled instant where `ending_on` includes the
     labelled day: the label is the close, so the period opens seven days
     before it. The two lower to the same variant and differ only in the
     offset -- 0 here, one day for ending_on -- which is the whole day they
     differ by. *)
  let m = compile_expect_ok
    (covers_model_with
       (cases_stream "    covers        = closing_at(time, 7 'days)\n")) in
  match covers_of m with
  | Some (Ir.CoversUntil (offset, d)) ->
    Alcotest.(check (float 1e-12)) "closes AT the label" 0.0 offset;
    Alcotest.(check (float 1e-12)) "seven days wide" 7.0 d
  | _ -> Alcotest.fail "closing_at did not lower to a stop-anchored period"

let test_closing_at_without_a_width_is_rejected () =
  compile_expect_error_code ~code:"E349" ~contains:"needs a width"
    (covers_model_with (cases_stream "    covers        = closing_at(time)\n"))

let test_window_columns_are_the_declaration () =
  let m = compile_expect_ok
    (covers_model_with {|  cases {
    columns       { onset_from : window_start, onset_stop : window_stop, cases : count }
    projected     = incidence(infection)
    cases         ~ poisson(rate = projected)
  }|}) in
  match covers_of m with
  | Some Ir.CoversWindowColumns -> ()
  | _ -> Alcotest.fail "a window pair did not lower to CoversWindowColumns"

let test_undeclared_incidence_stream_is_rejected () =
  (* An interval stream must state its period: there is no default, because
     the same label means different spans in different files, and a guess is
     silently wrong for someone. The hint names every form and where to read
     about them. *)
  compile_expect_error_code ~code:"E350" ~contains:"what period each row covers"
    (covers_model_with (cases_stream ""));
  compile_expect_error_code ~code:"E350" ~contains:"closing_at"
    (covers_model_with (cases_stream ""))

let test_prevalence_stream_declares_nothing_and_compiles () =
  (* A state reading has no window to state; requiring one would be E348's
     mirror image. *)
  let m = compile_expect_ok (covers_model_with {|  prev {
    columns       { time : time, prev : count }
    projected     = I
    emit_schedule = every 1 'days
    prev          ~ poisson(rate = projected)
  }|}) in
  Alcotest.(check bool) "no period on an instant stream" true (covers_of m = None)

let test_covers_on_a_prevalence_stream_is_rejected () =
  compile_expect_error_code ~code:"E348" ~contains:"instant"
    (covers_model_with {|  prev {
    columns   { time : time, prev : count }
    covers    = day(time)
    projected = I
    prev      ~ poisson(rate = projected)
  }|})

let test_window_columns_on_a_prevalence_stream_are_rejected () =
  compile_expect_error_code ~code:"E348" ~contains:"instant"
    (covers_model_with {|  prev {
    columns   { a : window_start, b : window_stop, prev : count }
    projected = I
    prev      ~ poisson(rate = projected)
  }|})

(* ── Proportion of flows over a window ────────────────────────────────────────
   docs/dev/proposals/2026-09-09-proportion-of-flows-over-a-window.md.
   A stream measuring "of this window's events, what fraction were of kind A"
   is the ratio of two flows accumulated over the same window. It lowers to
   `FlowRatio`, is interval-valued (so `covers` is required and E348 never
   fires), and is dimensionless (so it pairs with the proportion families and
   a count family refuses it). The instant spelling — a ratio of transition
   rates — is E352 unless written `prevalence(of = ..., among = ...)`. *)

let sihd_with_obs ?(extra = "") obs_block =
  Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, H, Dc, Df }
    let N = S + I + H
    %s
    parameters {
      beta : rate     in [0.01, 2.0]
      eta  : rate     in [0.01, 1.0]
      mu_c : rate     in [0.001, 0.5]
      mu_f : rate     in [0.001, 0.5]
      iota : positive in [0.0, 1.0]
      phi  : positive in [1.0, 1000.0]
      N0   : count    in [100, 100000]
      I0   : count    in [1, 1000]
    }
    transitions {
      infection   : S --> I  @ beta * S * I / N
      hospitalise : I --> H  @ eta * I
      die_comm    : I --> Dc @ mu_c * I
      die_fac     : H --> Df @ mu_f * H
    }
    observations { %s }
    init { S = N0 - I0  I = I0 }
    simulate { from = 0 'days  to = 70 'days }
  |} extra obs_block

let comm_frac_stream ?(covers = "covers        = closing_at(time, 7 'days)")
    ?(columns = "columns       { time : time, comm_deaths : count, n_deaths : count }")
    ?(lik = "comm_deaths   ~ binomial(n = n_deaths, p = projected)")
    projected =
  Printf.sprintf {|
    comm_frac {
      %s
      %s
      projected     = %s
      emit_schedule = every 7 'days
      %s
    }
  |} columns covers projected lik

(* The column list for a likelihood that reads no denominator column — a
   declared-but-unread column is its own error (E277), which would mask the
   dimension check these tests are about. *)
let no_denominator = "columns       { time : time, comm_deaths : count }"

let window_ratio = "incidence(die_comm) / (incidence(die_comm) + incidence(die_fac))"
let rate_ratio   = "mu_c * I / (mu_c * I + mu_f * H)"

let expect_flow_ratio ~num ~den src =
  let m = compile_expect_ok src in
  match (List.hd m.observations).projection with
  | Ir.FlowRatio { numerator; denominator } ->
    Alcotest.(check (list string)) "numerator flows" num numerator;
    Alcotest.(check (list string)) "denominator flows" den denominator
  | _ -> Alcotest.fail "expected a FlowRatio projection"

let test_flow_ratio_lowers () =
  expect_flow_ratio ~num:["die_comm"] ~den:["die_comm"; "die_fac"]
    (sihd_with_obs (comm_frac_stream window_ratio))

(* Case fatality within a window: a ratio of different transitions, with no
   subset rule — it may exceed 1 for a particle whose deaths outrun its
   cases, and the binomial then scores that particle -inf, which is the
   truthful answer (the proposal's Decisions, item 4). *)
let test_flow_ratio_of_different_flows_lowers () =
  expect_flow_ratio ~num:["die_comm"; "die_fac"] ~den:["infection"]
    (sihd_with_obs (comm_frac_stream
       "(incidence(die_comm) + incidence(die_fac)) / incidence(infection)"))

(* Each side goes through the walker a projection's `+`/`sum` already does,
   so a stratified family is pooled and indexed inside a ratio exactly as it
   is outside one. *)
let test_flow_ratio_stratified_sides_lower () =
  let m = compile_expect_ok (stratified_age_seir_with_obs {|
    observations {
      child_frac {
        columns       { time : time, child_cases : count, cases_split : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection[child]) / sum(a in age, incidence(infection[a]))
        emit_schedule = every 7 'days
        child_cases   ~ binomial(n = cases_split, p = projected)
      }
    }
  |}) in
  match (List.hd m.observations).projection with
  | Ir.FlowRatio { numerator; denominator } ->
    Alcotest.(check (list string)) "numerator" ["infection_child"] numerator;
    Alcotest.(check (list string)) "denominator"
      ["infection_child"; "infection_adult"] denominator
  | _ -> Alcotest.fail "expected a FlowRatio projection"

(* The ratio is taken over the row's window, so the stream is interval-valued:
   `covers` is carried into the IR, is required (E350 without it), and E348 —
   the "a state reading has no window" refusal — never fires on it. *)
let test_flow_ratio_carries_its_covers () =
  let m = compile_expect_ok (sihd_with_obs (comm_frac_stream window_ratio)) in
  match (List.hd m.observations).covers with
  | Some (Ir.CoversUntil (offset, span)) ->
    Alcotest.(check (float 1e-12)) "closing_at offset" 0.0 offset;
    Alcotest.(check (float 1e-12)) "closing_at span" 7.0 span
  | _ -> Alcotest.fail "a ratio stream carries the window it declared"

let test_flow_ratio_without_covers_is_e350 () =
  compile_expect_error_code ~code:"E350" ~contains:"what period each row covers"
    (sihd_with_obs (comm_frac_stream ~covers:"" window_ratio))

let test_flow_ratio_never_meets_e348 () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"test_err"
      (sihd_with_obs (comm_frac_stream window_ratio)) in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ -> ()
  | Error e ->
    if contains_substring ~needle:"\"code\":\"E348\"" e then
      Alcotest.failf "E348 fired on a ratio stream, which accumulates: %s" e
    else Alcotest.failf "a declared ratio stream must compile, got: %s" e

(* Everything else E341 refused stays refused, each by name. *)
let test_flow_ratio_weighted_side_is_e341 () =
  compile_expect_error_code ~code:"E341" ~contains:"not a sum of flows"
    (sihd_with_obs (comm_frac_stream
       "0.5 * incidence(die_comm) / (incidence(die_comm) + incidence(die_fac))"))

let test_flow_ratio_state_side_is_e341 () =
  compile_expect_error_code ~code:"E341" ~contains:"not a sum of flows"
    (sihd_with_obs (comm_frac_stream "incidence(die_comm) / N"))

let test_flow_ratio_constant_numerator_is_e341 () =
  compile_expect_error_code ~code:"E341" ~contains:"not a sum of flows"
    (sihd_with_obs (comm_frac_stream "1 / incidence(die_comm)"))

let test_flow_ratio_subtraction_in_a_side_is_e341 () =
  compile_expect_error_code ~code:"E341" ~contains:"not a sum of flows"
    (sihd_with_obs (comm_frac_stream
       "(incidence(die_comm) - incidence(die_fac)) / incidence(die_comm)"))

let test_flow_ratio_second_division_is_e341 () =
  compile_expect_error_code ~code:"E341" ~contains:"not a sum of flows"
    (sihd_with_obs (comm_frac_stream
       "incidence(die_comm) / incidence(die_fac) / incidence(infection)"))

(* The rewritten E341 names the ratio as an admitted shape, so a modeller
   refused here is shown the route to the window fraction rather than left
   with the rate spelling as the only form that compiles. *)
let test_e341_names_the_ratio_form () =
  compile_expect_error_code ~code:"E341" ~contains:"divide one such sum by another"
    (sihd_with_obs (comm_frac_stream "incidence(die_comm) / N"))

(* A flow named twice within one side is E342 as in a plain union; the same
   flow on both sides is the expected shape and is not a collision. *)
let test_flow_ratio_flow_twice_in_one_side_is_e342 () =
  compile_expect_error_code ~code:"E342" ~contains:"twice"
    (sihd_with_obs (comm_frac_stream
       "incidence(die_comm) / (incidence(die_comm) + incidence(die_comm))"))

(* A `where` that prunes every level of one side would leave `x / 0` — a
   projection that is NaN on every row. An empty plain sum lowers to a literal
   zero; an empty side of a ratio is refused by name instead. *)
let test_flow_ratio_empty_side_is_e351 () =
  compile_expect_error_code ~code:"E351" ~contains:"denominator"
    (stratified_age_seir_with_obs {|
      observations {
        child_frac {
          columns       { time : time, child_cases : count, cases_split : count }
          covers        = closing_at(time, 7 'days)
          projected     = incidence(infection[child])
                          / sum(a in age where a == child and a == adult, incidence(infection[a]))
          emit_schedule = every 7 'days
          child_cases   ~ binomial(n = cases_split, p = projected)
        }
      }
    |})

(* Making the instant spelling loud. A ratio of transition rates would compile
   as a state expression read at the row's instant, which differs from the
   window fraction, worst at the epidemic peak. It is E352, naming both
   spellings. *)
let test_rate_ratio_is_e352 () =
  compile_expect_error_code ~code:"E352" ~contains:"read at the row's instant"
    (sihd_with_obs (comm_frac_stream ~covers:"" rate_ratio))

let test_e352_names_the_window_spelling () =
  compile_expect_error_code ~code:"E352" ~contains:window_ratio
    (sihd_with_obs (comm_frac_stream ~covers:"" rate_ratio))

let test_e352_names_the_instant_spelling () =
  compile_expect_error_code ~code:"E352" ~contains:"prevalence(of = "
    (sihd_with_obs (comm_frac_stream ~covers:"" rate_ratio))

let test_e352_names_the_transitions () =
  compile_expect_error_code ~code:"E352" ~contains:"rate of `die_fac`"
    (sihd_with_obs (comm_frac_stream ~covers:"" rate_ratio))

(* The reporting model's own stream, in shape: an import term with no
   transition sits beside the rate. The check fires on the terms that are
   rates, and the hint says what to do with the one that is not. *)
let test_rate_ratio_with_an_import_term_is_e352 () =
  compile_expect_error_code ~code:"E352" ~contains:"`iota` match no transition's rate"
    (sihd_with_obs (comm_frac_stream ~covers:""
       "(mu_c * I + iota) / ((mu_c * I + iota) + mu_f * H)"))

(* The check reaches a let-bound spelling too: the comparison is on the
   lowered expression, not on the surface text. *)
let test_rate_ratio_through_a_let_is_e352 () =
  compile_expect_error_code ~code:"E352" ~contains:"read at the row's instant"
    (sihd_with_obs ~extra:(Printf.sprintf "let frac = %s" rate_ratio)
       (comm_frac_stream ~covers:"" "frac"))

(* `prevalence(of = ..., among = ...)` is the explicit instant spelling. *)
let test_prevalence_of_a_rate_ratio_is_the_explicit_instant_form () =
  let m = compile_expect_ok (sihd_with_obs (comm_frac_stream ~covers:""
    "prevalence(of = mu_c * I, among = mu_c * I + mu_f * H)")) in
  match (List.hd m.observations).projection with
  | Ir.DerivedExpr _ -> ()
  | _ -> Alcotest.fail "prevalence(of, among) lowers to a derived instant reading"

(* A ratio of two prevalences (`I / N`) mentions no transition rate and is
   the ordinary proportion projection; E352 has no false positive on it. *)
let test_prevalence_proportion_is_not_e352 () =
  ignore (compile_expect_ok (sihd_with_obs (comm_frac_stream ~covers:"" "I / N")))

(* Dimension: a ratio of two accumulated counts is dimensionless, so a count
   family refuses it with the existing E304 and every proportion family
   accepts it. This file runs with dimcheck disabled, so these three enable
   it for their own compile. *)
let test_flow_ratio_is_refused_by_a_count_family () =
  with_dim_check_enabled (fun () ->
    compile_expect_error_code ~code:"E304" ~contains:"count"
      (sihd_with_obs (comm_frac_stream ~columns:no_denominator
         ~lik:"comm_deaths ~ poisson(rate = projected)" window_ratio)))

let test_flow_ratio_pairs_with_the_k_of_n_families () =
  with_dim_check_enabled (fun () ->
    List.iter (fun lik ->
      ignore (compile_expect_ok (sihd_with_obs (comm_frac_stream ~lik window_ratio))))
      [ "comm_deaths ~ binomial(n = n_deaths, p = projected)";
        "comm_deaths ~ beta_binomial(n = n_deaths, mean = projected, concentration = phi)" ];
    ignore (compile_expect_ok (sihd_with_obs (comm_frac_stream ~columns:no_denominator
      ~lik:"comm_deaths ~ bernoulli(p = projected)" window_ratio))))

let test_flow_ratio_pairs_with_beta () =
  with_dim_check_enabled (fun () ->
    ignore (compile_expect_ok (sihd_with_obs {|
      comm_frac {
        columns       { time : time, comm_frac : probability }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(die_comm) / (incidence(die_comm) + incidence(die_fac))
        emit_schedule = every 7 'days
        comm_frac     ~ beta(mean = projected, concentration = phi)
      }
    |})))

(* ── Stream-local accumulated flow bindings (IR 0.57, gh#1456) ────────── *)

let sihd_flow_bindings_model obs_block =
  Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, H, D }
    parameters {
      beta : rate  gamma : rate  mu_c : rate  mu_f : rate
      N0 : count  I0 : count  phi : real  tau : count  p0 : probability
      a0 : count  b0 : count
    }
    transitions {
      infect   : S --> I @ beta * S * I / N0
      hosp     : I --> H @ gamma * I
      die_comm : I --> D @ mu_c * I
      die_fac  : H --> D @ mu_f * H
    }
    init { S = N0 - I0  I = I0  H = 0  D = 0 }
    observations {
      %s
    }
    simulate { from = 0  to = 30  dt = 1 'days }
  |} obs_block

let test_flow_bindings_form1_regularized_beta_binomial () =
  with_dim_check_enabled (fun () ->
    let m = compile_expect_ok (sihd_flow_bindings_model {|
      comm_frac {
        columns       { time : time, comm_deaths : count, n_deaths : count }
        covers        = closing_at(time, 7 'days)
        let comm      = incidence(die_comm)
        let fac       = incidence(die_fac)
        projected     = (comm + tau * p0) / (comm + fac + tau)
        emit_schedule = every 7 'days
        comm_deaths   ~ beta_binomial(n = n_deaths, mean = projected, concentration = phi)
      }
    |}) in
    let obs = List.hd m.observations in
    (match obs.projection with
     | Ir.FlowBindings { bindings; projected = Some _ } ->
       Alcotest.(check (list string)) "binding names" ["comm"; "fac"]
         (List.map (fun (b : Ir.obs_flow_binding) -> b.ofb_name) bindings);
       Alcotest.(check (list (list string))) "binding flows" [["die_comm"]; ["die_fac"]]
         (List.map (fun (b : Ir.obs_flow_binding) -> b.ofb_flows) bindings)
     | _ -> Alcotest.fail "expected FlowBindings with projected = Some _");
    (* Autodiff: projection_flow_grad has both comm and fac; alpha.grad has tau, p0, phi;
       alpha.proj_grad is Some; alpha.flow_grad is empty (no double-counting). *)
    Alcotest.(check bool) "projection_flow_grad has comm" true
      (List.mem_assoc "comm" obs.projection_flow_grad);
    Alcotest.(check bool) "projection_flow_grad has fac" true
      (List.mem_assoc "fac" obs.projection_flow_grad);
    (match obs.likelihood with
     | Ir.BetaBinomial { alpha; beta; _ } ->
       Alcotest.(check bool) "alpha.proj_grad is Some" true (Option.is_some alpha.proj_grad);
       Alcotest.(check int) "alpha.flow_grad empty (no double count)" 0 (List.length alpha.flow_grad);
       Alcotest.(check bool) "alpha.grad has tau" true (List.mem_assoc "tau" alpha.grad);
       Alcotest.(check bool) "alpha.grad has p0" true (List.mem_assoc "p0" alpha.grad);
       Alcotest.(check bool) "alpha.grad has phi" true (List.mem_assoc "phi" alpha.grad);
       Alcotest.(check bool) "beta.grad has tau" true (List.mem_assoc "tau" beta.grad)
     | _ -> Alcotest.fail "expected BetaBinomial");
    (* JSON round-trip *)
    let json = Serde.model_to_string m in
    match Serde.model_of_string json with
    | Ok m2 ->
      Alcotest.(check bool) "serde round-trip preserves FlowBindings"
        true (obs.projection = (List.hd m2.observations).projection)
    | Error msg -> Alcotest.failf "serde round-trip failed: %s" msg)

let test_flow_bindings_form2_omitted_projected () =
  with_dim_check_enabled (fun () ->
    let m = compile_expect_ok (sihd_flow_bindings_model {|
      comm_frac {
        columns       { time : time, comm_deaths : count, n_deaths : count }
        covers        = closing_at(time, 7 'days)
        let comm      = incidence(die_comm)
        let fac       = incidence(die_fac)
        emit_schedule = every 7 'days
        comm_deaths   ~ beta_binomial(
          n = n_deaths,
          alpha = phi * (comm + tau * p0) / (comm + fac + tau),
          beta  = phi * (fac + tau * (1 - p0)) / (comm + fac + tau))
      }
    |}) in
    let obs = List.hd m.observations in
    (match obs.projection with
     | Ir.FlowBindings { bindings; projected = None } ->
       Alcotest.(check (list string)) "binding names" ["comm"; "fac"]
         (List.map (fun (b : Ir.obs_flow_binding) -> b.ofb_name) bindings)
     | _ -> Alcotest.fail "expected FlowBindings with projected = None");
    Alcotest.(check int) "projection_flow_grad empty when projected = None"
      0 (List.length obs.projection_flow_grad);
    (match obs.likelihood with
     | Ir.BetaBinomial { alpha; beta; _ } ->
       Alcotest.(check bool) "alpha.proj_grad is None" true (Option.is_none alpha.proj_grad);
       Alcotest.(check bool) "alpha.flow_grad has comm" true (List.mem_assoc "comm" alpha.flow_grad);
       Alcotest.(check bool) "alpha.flow_grad has fac" true (List.mem_assoc "fac" alpha.flow_grad);
       Alcotest.(check bool) "beta.flow_grad has comm" true (List.mem_assoc "comm" beta.flow_grad);
       Alcotest.(check bool) "beta.flow_grad has fac" true (List.mem_assoc "fac" beta.flow_grad);
       Alcotest.(check bool) "alpha.grad has tau" true (List.mem_assoc "tau" alpha.grad)
     | _ -> Alcotest.fail "expected BetaBinomial");
    let json = Serde.model_to_string m in
    match Serde.model_of_string json with
    | Ok m2 ->
      Alcotest.(check bool) "serde round-trip preserves projected=None"
        true (obs.projection = (List.hd m2.observations).projection)
    | Error msg -> Alcotest.failf "serde round-trip failed: %s" msg)

let test_flow_bindings_indexed_weighted_sum () =
  with_dim_check_enabled (fun () ->
    let src = {|
      time_unit = 'days
      dimensions { age = [child, adult] }
      compartments { S, I, R }
      stratify(by = age)
      parameters {
        beta : rate  gamma : rate  N0 : count  I0 : count
        rho[age] : probability
      }
      transitions {
        infect[a in age]  : S[a] --> I[a] @ beta * S[a] * I[a] / N0
        recover[a in age] : I[a] --> R[a] @ gamma * I[a]
      }
      init { S[a in age] = N0 - I0  I[a in age] = I0  R[a in age] = 0 }
      observations {
        weighted_cases {
          columns       { time : time, cases : count }
          covers        = closing_at(time, 7 'days)
          let inc[a in age] = incidence(infect[a])
          projected     = sum(a in age, rho[a] * inc[a])
          emit_schedule = every 7 'days
          cases         ~ poisson(rate = projected)
        }
      }
      simulate { from = 0  to = 30  dt = 1 'days }
    |} in
    let m = compile_expect_ok src in
    let obs = List.hd m.observations in
    match obs.projection with
    | Ir.FlowBindings { bindings; projected = Some _ } ->
      Alcotest.(check (list string)) "expanded indexed flow bindings"
        ["inc_child"; "inc_adult"]
        (List.map (fun (b : Ir.obs_flow_binding) -> b.ofb_name) bindings);
      Alcotest.(check bool) "projection_flow_grad has inc_child"
        true (List.mem_assoc "inc_child" obs.projection_flow_grad);
      Alcotest.(check bool) "projection_flow_grad has inc_adult"
        true (List.mem_assoc "inc_adult" obs.projection_flow_grad)
    | _ -> Alcotest.fail "expected FlowBindings")

let test_flow_bindings_rejections () =
  (* Missing covers -> E350 *)
  compile_expect_error_code ~code:"E350" ~contains:"covers"
    (sihd_flow_bindings_model {|
      comm_frac {
        columns       { time : time, comm_deaths : count, n_deaths : count }
        let comm      = incidence(die_comm)
        let fac       = incidence(die_fac)
        projected     = comm / (comm + fac)
        comm_deaths   ~ binomial(n = n_deaths, p = projected)
      }
    |});
  (* Non-flow RHS -> E341 *)
  compile_expect_error_code ~code:"E341" ~contains:"flow binding"
    (sihd_flow_bindings_model {|
      comm_frac {
        columns       { time : time, comm_deaths : count, n_deaths : count }
        covers        = closing_at(time, 7 'days)
        let comm      = I
        comm_deaths   ~ binomial(n = n_deaths, p = comm)
      }
    |});
  (* Duplicate flow within one binding -> E342 *)
  compile_expect_error_code ~code:"E342" ~contains:"twice"
    (sihd_flow_bindings_model {|
      comm_frac {
        columns       { time : time, comm_deaths : count, n_deaths : count }
        covers        = closing_at(time, 7 'days)
        let comm      = incidence(die_comm) + incidence(die_comm)
        comm_deaths   ~ binomial(n = n_deaths, p = comm)
      }
    |});
  (* Duplicate binding name -> E122 *)
  compile_expect_error_code ~code:"E122" ~contains:"twice"
    (sihd_flow_bindings_model {|
      comm_frac {
        columns       { time : time, comm_deaths : count, n_deaths : count }
        covers        = closing_at(time, 7 'days)
        let comm      = incidence(die_comm)
        let comm      = incidence(die_fac)
        comm_deaths   ~ binomial(n = n_deaths, p = comm)
      }
    |});
  (* Shadowing a compartment -> E283 *)
  compile_expect_error_code ~code:"E283" ~contains:"shadows"
    (sihd_flow_bindings_model {|
      comm_frac {
        columns       { time : time, comm_deaths : count, n_deaths : count }
        covers        = closing_at(time, 7 'days)
        let I         = incidence(die_comm)
        comm_deaths   ~ binomial(n = n_deaths, p = I)
      }
    |});
  (* ObsFlowRef inside binomial.n -> E341 *)
  compile_expect_error_code ~code:"E341" ~contains:"cannot reference"
    (sihd_flow_bindings_model {|
      comm_frac {
        columns       { time : time, comm_deaths : count }
        covers        = closing_at(time, 7 'days)
        let comm      = incidence(die_comm)
        let fac       = incidence(die_fac)
        comm_deaths   ~ binomial(n = comm + fac, p = comm / (comm + fac))
      }
    |});
  (* Referencing `projected` when omitted -> E266 *)
  compile_expect_error_code ~code:"E266" ~contains:"projected"
    (sihd_flow_bindings_model {|
      comm_frac {
        columns       { time : time, comm_deaths : count, n_deaths : count }
        covers        = closing_at(time, 7 'days)
        let comm      = incidence(die_comm)
        comm_deaths   ~ binomial(n = n_deaths, p = projected)
      }
    |});
  (* Shadowing a scalar parameter -> E283 *)
  compile_expect_error_code ~code:"E283" ~contains:"shadows"
    (sihd_flow_bindings_model {|
      comm_frac {
        columns       { time : time, comm_deaths : count, n_deaths : count }
        covers        = closing_at(time, 7 'days)
        let beta      = incidence(die_comm)
        comm_deaths   ~ binomial(n = n_deaths, p = beta)
      }
    |});
  (* Unindexed flow binding shadowing an expanded compartment cell -> E283,
     and indexed flow binding colliding with a scalar parameter, a model let,
     or a forcing function -> E279. *)
  let stratified_collision_model ~extra_params ~extra_lets ~extra_forcing obs_block =
    Printf.sprintf {|
      time_unit = 'days
      dimensions { age = [child, adult] }
      compartments { S, I, R }
      stratify(by = age)
      parameters {
        beta : rate  gamma : rate  N0 : count  I0 : count
        %s
      }
      %s
      %s
      transitions {
        infection[a in age] : S[a] --> I[a] @ beta * S[a] * I[a] / N0
        recovery[a in age]  : I[a] --> R[a] @ gamma * I[a]
      }
      init { S[a in age] = N0 - I0  I[a in age] = I0  R[a in age] = 0 }
      observations {
        %s
      }
      simulate { from = 0  to = 14  dt = 1 'days }
    |} extra_params extra_lets extra_forcing obs_block
  in
  (* Scalar flow binding shadowing expanded compartment cell `I_child` *)
  compile_expect_error_code ~code:"E283" ~contains:"I_child"
    (stratified_collision_model ~extra_params:"" ~extra_lets:"" ~extra_forcing:"" {|
      cases {
        columns   { time : time, cases : count }
        covers    = closing_at(time, 7 'days)
        let I_child = incidence(infection[child])
        cases     ~ poisson(rate = I_child)
      }
    |});
  (* Indexed flow binding `f[a in age]` expanding to `f_child`, colliding with scalar parameter `f_child` *)
  compile_expect_error_code ~code:"E279" ~contains:"f_child"
    (stratified_collision_model ~extra_params:"f_child : positive" ~extra_lets:"" ~extra_forcing:"" {|
      cases {
        columns   { time : time, cases : count }
        covers    = closing_at(time, 7 'days)
        let f[a in age] = incidence(infection[a])
        cases     ~ poisson(rate = f[child] + f[adult])
      }
    |});
  (* Indexed flow binding `f[a in age]` expanding to `f_child`, colliding with model let `f_child` *)
  compile_expect_error_code ~code:"E279" ~contains:"f_child"
    (stratified_collision_model ~extra_params:"" ~extra_lets:"let f_child = beta * 2.0" ~extra_forcing:"" {|
      cases {
        columns   { time : time, cases : count }
        covers    = closing_at(time, 7 'days)
        let f[a in age] = incidence(infection[a])
        cases     ~ poisson(rate = f[child] + f[adult])
      }
    |});
  (* Indexed flow binding `f[a in age]` expanding to `f_child`, colliding with forcing function `f_child` *)
  compile_expect_error_code ~code:"E279" ~contains:"f_child"
    (stratified_collision_model ~extra_params:"" ~extra_lets:""
      ~extra_forcing:"forcing { f_child : sinusoidal 'ratio { amplitude = 0.1  period = 365  phase = 0  baseline = 1.0 } }" {|
      cases {
        columns   { time : time, cases : count }
        covers    = closing_at(time, 7 'days)
        let f[a in age] = incidence(infection[a])
        cases     ~ poisson(rate = f[child] + f[adult])
      }
    |})

(* gh#875. E341 refuses a projection that mixes a flow with a state read and
   returns a `DerivedExpr (Const 0.0)` placeholder in its place. The defect:
   `lower_covers` read that placeholder as a state reading at an instant and
   fired E348 on the same stream, telling the reader to remove a `covers` line
   that is not the problem while the projection that is the problem sits
   above it.

   The projection here divides a flow by a population — a shape E341 refuses
   (a ratio of two flow sums is admitted; a state on either side is not) —
   and the test asserts only which diagnostics the modeler sees. *)
let divided_incidence_with_covers = {|
time_unit = 'days
compartments { S, I, R, D }
let N = S + I + R + D
parameters { beta : rate  gamma : rate  mu : rate  N0 : count  I0 : count }
observations {
  cfr {
    columns       { time : time, deaths : count }
    covers        = day(time)
    projected     = incidence(death) / N
    emit_schedule = every 1 'days
    deaths        ~ poisson(rate = projected)
  }
}
transitions {
  infection : S --> I @ beta * S * I / N
  recovery  : I --> R @ gamma * I
  death     : I --> D @ mu * I
}
init { S = N0 - I0  I = I0  R = 0  D = 0 }
simulate { from = 0 'days  to = 10 'days }
|}

let test_e348_does_not_pile_on_after_e341 () =
  Diagnostics.json_errors_mode := true;
  let result = Compiler.compile ~name:"test_err" divided_incidence_with_covers in
  Diagnostics.json_errors_mode := false;
  match result with
  | Ok _ ->
    Alcotest.fail "a divided projection must still be refused by E341"
  | Error e ->
    if not (contains_substring ~needle:"\"code\":\"E341\"" e) then
      Alcotest.failf "expected E341 on the projection, got: %s" e;
    if contains_substring ~needle:"\"code\":\"E348\"" e then
      Alcotest.failf
        "E348 piled on after E341: the placeholder projection is not an \
         instant state read, and the `covers` line is not the problem. Got: %s" e

let test_half_a_window_pair_is_rejected () =
  compile_expect_error_code ~code:"E347" ~contains:"window_stop"
    (covers_model_with {|  cases {
    columns   { a : window_start, cases : count }
    projected = incidence(infection)
    cases     ~ poisson(rate = projected)
  }|})

let test_two_sets_of_temporal_columns_are_rejected () =
  compile_expect_error_code ~code:"E347" ~contains:"temporal columns"
    (covers_model_with {|  cases {
    columns   { time : time, a : window_start, b : window_stop, cases : count }
    projected = incidence(infection)
    cases     ~ poisson(rate = projected)
  }|})

let test_covers_alongside_window_columns_is_rejected () =
  compile_expect_error_code ~code:"E347" ~contains:"only one of them"
    (covers_model_with {|  cases {
    columns   { a : window_start, b : window_stop, cases : count }
    covers    = day(time)
    projected = incidence(infection)
    cases     ~ poisson(rate = projected)
  }|})

let test_covers_naming_another_column_is_rejected () =
  compile_expect_error_code ~code:"E347" ~contains:"time column"
    (covers_model_with (cases_stream "    covers        = day(onset)\n"))

let test_day_with_a_width_is_rejected () =
  compile_expect_error_code ~code:"E349" ~contains:"already one day"
    (covers_model_with
       (cases_stream "    covers        = day(time, 7 'days)\n"))

let test_starting_on_without_a_width_is_rejected () =
  compile_expect_error_code ~code:"E349" ~contains:"width"
    (covers_model_with (cases_stream "    covers        = starting_on(time)\n"))

let test_unknown_covers_form_is_rejected () =
  compile_expect_error_code ~code:"E349" ~contains:"fortnight"
    (covers_model_with (cases_stream "    covers        = fortnight(time)\n"))

let test_covers_width_naming_a_column_is_rejected () =
  (* There is no column-valued width form: `window_start`/`window_stop`
     already states a per-row window exactly, and a duration column would be a
     second spelling needing its own included-endpoint convention. The error
     has to point at the primitive, not just refuse. *)
  compile_expect_error_code ~code:"E349" ~contains:"window_start"
    (covers_model_with {|  cases {
    columns       { time : time, days_covered : count, cases : count }
    covers        = ending_on(time, days_covered)
    projected     = incidence(infection)
    emit_schedule = every 1 'days
    cases         ~ poisson(rate = projected)
  }|})

(* ── Time positions: census coverage (test 1.1 of
   docs/dev/proposals/2026-11-16-calendar-durations-by-position.md) ──────────

   Every time position the census lists must have been lowered by the
   expander's [Lower] function for its kind. A site that folds a time without
   going through [Lower] leaves its position unrecorded, and this fails. *)

let census_uncovered (d : Compiler.compile_detail) =
  let lowered = d.Compiler.ctx.Expander.lowered in
  List.filter_map (fun (Ast.Time_pos.Any p) ->
    let k = (Ast.Time_pos.kind_name p.Ast.Time_pos.kind, Ast.Time_pos.loc p,
             Ast.Time_pos.expr p) in
    if Hashtbl.mem lowered k then None
    else
      let l = Ast.Time_pos.loc p in
      Some (Printf.sprintf "%s at %d:%d (%s)"
              (Ast.Time_pos.kind_name p.Ast.Time_pos.kind) l.Ast.line l.Ast.col
              (Time_typing.show_short (Ast.Time_pos.expr p))))
    (Time_census.census d.Compiler.decls)

(* The positions of every kind, under an origin, in one model that compiles. *)
let census_scratch_model = {|time_unit = 'days
origin = date("2020-01-01")

compartments { S, I, R, V }

let N = S + I + R + V

parameters {
  beta  : rate        in [0.1, 2.0]
  gamma : rate        in [0.05, 0.5]
  cov   : probability in [0.0, 1.0]
  tau   : instant     in [0 'days, 120 'days]
  delay : duration    in [1 'days, 30 'days]
  rho   : probability in [0.0, 1.0]
}

forcing {
  school : periodic 'ratio {
    period = 365 'days
    step   = 1 'days
    on     = [7 'days : 100 'days]
  }
  wave : sinusoidal 'ratio {
    amplitude = 0.2
    period    = 365 'days
    phase     = 30 'days
    baseline  = 1.0
    lag       = 7 'days
  }
  steps : piecewise 'ratio {
    breakpoints = [date("2020-03-01"), 120 'days]
    values      = [1.0, 0.8, 0.6]
  }
  knots : interpolated 'ratio {
    times  = [0 'days, date("2020-06-01")]
    values = [1.0, 2.0]
  }
  smooth_f : bspline 'ratio {
    window  = [0 'days, 200 'days]
    n_basis = 4
    coefs   = [1.0, 1.0, 1.0, 1.0]
  }
}

transitions {
  infection : S --> I @ beta * school(t) * wave(t) * steps(t) * knots(t) * smooth_f(t) * (if t >= tau then 0.5 else 1.0) * (if t - 7 'days > tau then 1.0 else 1.0) * S * I / N
  recovery  : I --> R @ gamma * I
}

interventions {
  sia : transfer(fraction = cov, from = S, to = V)
    at [add_calendar_months(origin, 1), date("2020-04-01") + 7 'days, date_range(origin, count = 2, calendar_months = 3)]
  boost : transfer(fraction = cov, from = R, to = V) { every = 30 'days  from = 10 'days  to = 200 'days }
  seed : add(I, 5) every 90 'days at_day 3 'days
}

observations {
  weekly_cases {
    columns       { time : time, weekly_cases : count }
    covers        = closing_at(time, 7 'days)
    projected     = incidence(infection)
    emit_schedule = every 7 'days
    weekly_cases  ~ poisson(rate = rho * projected)
  }
  monthly_cases {
    columns       { time : time, monthly_cases : count }
    covers        = ending_on(time, 7 'days)
    projected     = incidence(infection)
    emit_schedule = at [30 'days, date("2020-03-01")]
    monthly_cases ~ poisson(rate = rho * projected)
  }
}

reactive_interventions {
  mop : when sum_observed(weekly_cases, window = 28 'days) >= 5 {
    after    = 7 'days
    action   = transfer(fraction = cov, from = S, to = V)
    cooldown = 60 'days
    once     = false
  }
}

quantities {
  peak_at = value_at(I, date("2020-03-01"))
  late    = value_at(I, 100 'days)
}

timepoints {
  start = origin
}

init { S = 990  I = 10 }

simulate {
  from = origin
  to   = add_calendar_years(origin, 1)
  dt   = 1 'days
}

output {
  trajectories { every = 1 'days }
}

scenarios {
  short { simulate { to = add_calendar_months(origin, 6) } }
}
|}

(* The output `at` list, a scenario horizon, a length-kind bound and a `t`
   offset written `d + t`. *)
let census_scratch_model_b = {|
time_unit = 'days
origin = date("2020-01-01")
compartments { S, I, R }
parameters {
  beta  : rate     in [0.1, 2.0]
  gamma : rate     in [0.05, 0.5]
  delay : duration in [1 'days, 30 'days]
}
transitions {
  infection : S --> I @ beta * (if 3 'days + t > 40 'days then 1.0 else 0.5) * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
init { S = 990  I = 10 }
simulate { from = 0 'days  to = date("2020-12-31") }
output { trajectories { at = [0 'days, 30 'days, date("2020-06-01")] } }
scenarios { longer { simulate { to = add_calendar_years(origin, 2) } } }
|}

let census_scratch_models = [census_scratch_model; census_scratch_model_b]

let test_time_census_coverage_scratch () =
  let kinds = ref [] in
  List.iter (fun src ->
    match Compiler.compile_detail_result ~name:"census" src with
    | Error e -> Alcotest.failf "scratch model failed to compile: %s" e
    | Ok d ->
      let ps = Time_census.census d.Compiler.decls in
      kinds := List.map (fun (Ast.Time_pos.Any p) ->
        Ast.Time_pos.kind_name p.Ast.Time_pos.kind) ps @ !kinds;
      (match census_uncovered d with
       | [] -> ()
       | missing ->
         Alcotest.failf "time positions not lowered through Lower:\n  %s"
           (String.concat "\n  " missing)))
    census_scratch_models;
  (* Every kind is represented, so the check is not vacuous for any of them. *)
  List.iter (fun k ->
    if not (List.mem k !kinds) then Alcotest.failf "no %s position in the scratch models" k)
    ["instant"; "cadence"; "runtime offset"; "span"; "phase"; "length"]

let test_time_census_coverage_goldens () =
  let files = Sys.readdir golden_dir |> Array.to_list
              |> List.filter (fun f -> Filename.check_suffix f ".camdl")
              |> List.sort compare in
  let checked = ref 0 in
  List.iter (fun f ->
    let path = Filename.concat golden_dir f in
    match Compiler.compile_detail_result ~name:f ~filename:path (read_file path) with
    | Error _ -> ()
    | Ok d ->
      incr checked;
      (match census_uncovered d with
       | [] -> ()
       | missing ->
         Alcotest.failf "%s: time positions not lowered through Lower:\n  %s" f
           (String.concat "\n  " missing))) files;
  if !checked < 20 then Alcotest.failf "only %d golden models compiled" !checked

(* The checks before expansion read the declarations back from the context
   ([Expander.current_declarations]). A kind of declaration left out of that
   list would go unchecked, so each model's sites are counted per kind on both
   sides. A `via` model is skipped: its lowering adds transitions. *)
let sites_scratch_model = {|
time_unit = 'days
compartments { S, I, R, W : derived = S + I }
parameters {
  d_E : duration in [1 'days, 9 'days]
  d_I : duration in [1 'days, 9 'days]
  cov : probability in [0.0, 1.0]
}
transitions {
  infection : S --> I @ S * I / (S + I + R) / d_E
  recovery  : I --> R @ I / d_I
}
init { S = 990  I = 10 }
simulate { from = 0 'days  to = 100 'days }
timepoints { midpoint = 50 'days }
interventions { sia : transfer(fraction = cov, from = S, to = R) at [40 'days] }
scenarios { with_sia { enable = [sia] } }
quantities { total = final(R) }
contrasts { averted = fitted.quantities.total - with_sia.quantities.total }
reparameterizations {
  total_and_share {
    replaces = [d_E, d_I]
    coordinates {
      whole : duration
      share : probability
    }
    to_model {
      d_E = whole * share
      d_I = whole * (1 - share)
    }
    from_model {
      whole = d_E + d_I
      share = d_E / (d_E + d_I)
    }
  }
}
|}

let test_current_declarations_hold_every_site () =
  let per_kind decls =
    List.map (fun (s : Expr_sites.site) -> s.kind) (Expr_sites.sites decls)
    |> List.sort compare
    |> List.fold_left (fun acc k ->
         match acc with
         | (k', n) :: rest when k' = k -> (k, n + 1) :: rest
         | _ -> (k, 1) :: acc) [] in
  let kinds = ref [] in
  let check ?filename name src =
    match Compiler.compile_detail_result ~name ?filename src with
    | Error _ -> ()
    | Ok d when d.Compiler.ctx.Expander.via_transitions <> [] -> ()
    | Ok d ->
      let written = per_kind d.Compiler.decls in
      kinds := List.map fst written @ !kinds;
      if written <> per_kind (Expander.current_declarations d.Compiler.ctx) then
        Alcotest.failf "%s: the context's declarations hold other sites than the model's" name
  in
  List.iter (check "scratch") (sites_scratch_model :: census_scratch_models);
  Sys.readdir golden_dir |> Array.iter (fun f ->
    if Filename.check_suffix f ".camdl" then
      let path = Filename.concat golden_dir f in
      check ~filename:path f (read_file path));
  let seen = List.length (List.sort_uniq compare !kinds) in
  Alcotest.(check int) "kinds of declaration covered" 21 seen

(* ── Time positions under an origin: refusals from a base known only at run
   time, their hints, and instant arithmetic (docs/dev/proposals/
   2026-11-16-calendar-durations-by-position.md, §8 Stage 1a) ──────────────── *)

(* A three-compartment SIR model with an origin (or none), extra parameters, a
   rate factor, extra blocks, and a `simulate { from to }`. *)
let tp_model ?(origin = Some "2020-01-01") ?(params = "") ?(rate = "1.0")
    ?(extra = "") ?from ?(to_ = "add_calendar_years(origin, 2)") () =
  let from = match from, origin with
    | Some f, _ -> f | None, Some _ -> "origin" | None, None -> "0" in
  Printf.sprintf {|
time_unit = 'days
%s
compartments { S, I, R }
parameters {
  beta  : rate in [0.1, 2.0]
  gamma : rate in [0.05, 0.5]
  %s
}
transitions {
  infection : S --> I @ beta * (%s) * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
init { S = 990  I = 10 }
%s
simulate { from = %s  to = %s }
|}
    (match origin with Some o -> Printf.sprintf "origin = date(%S)" o | None -> "")
    params rate extra from to_

(* Every diagnostic a compile emits, whether or not it succeeds. *)
let tp_diags src =
  let (detail, diags, _) = Compiler.front_end_collect ~name:"tp" src in
  match detail with
  | Some d -> List.rev d.Compiler.ctx.Expander.diags.Diagnostics.diags
  | None -> List.rev diags.Diagnostics.diags

let tp_show (ds : Diagnostics.diagnostic list) =
  String.concat "\n" (List.map (fun (d : Diagnostics.diagnostic) ->
    Printf.sprintf "  %s: %s\n    hint: %s" d.code d.message
      (Option.value d.hint ~default:"-")) ds)

(* Exactly the diagnostic [code] with [message] and [hint] is emitted, once. *)
let tp_expect ~code ~message ~hint src =
  let ds = tp_diags src in
  match List.filter (fun (d : Diagnostics.diagnostic) -> d.code = code && d.message = message) ds with
  | [d] ->
    if d.hint <> Some hint then
      Alcotest.failf "%s %S\n  expected hint: %s\n  got hint:      %s" code message hint
        (Option.value d.hint ~default:"<none>")
  | [] -> Alcotest.failf "expected %s %S; got:\n%s" code message (tp_show ds)
  | _ -> Alcotest.failf "%s %S emitted more than once:\n%s" code message (tp_show ds)

(* No diagnostic carries [code]. *)
let tp_expect_no ~code src =
  let ds = tp_diags src in
  if List.exists (fun (d : Diagnostics.diagnostic) -> d.code = code) ds then
    Alcotest.failf "expected no %s; got:\n%s" code (tp_show ds)

(* The hint every refusal from a base known only at run time carries. *)
let tp_runtime_hint span =
  Printf.sprintf
    "a calendar month from a date depends on which date it is, and the one-step \
     calendar rule resolves a step only from a date known when the model \
     compiles. State the offset in days: %s." span

let test_tp_refuse_t_offset_months () =
  tp_expect ~code:"E321"
    ~message:"calendar duration `1 'months` cannot move `t`, the model time, whose \
              date is known only when the model runs"
    ~hint:(tp_runtime_hint "`30 'days` (≈ 1 'months)")
    (tp_model ~params:"tau : instant in [0 'days, 100 'days]"
       ~rate:"if t - 1 'months > tau then 0.5 else 1.0" ())

let test_tp_refuse_runtime_param_base () =
  tp_expect ~code:"E321"
    ~message:"calendar duration `1 'months` in a comparison with `t` cannot move \
              `tau`, an instant parameter, whose date is known only when the model runs"
    ~hint:(tp_runtime_hint "`30 'days` (≈ 1 'months)")
    (tp_model ~params:"tau : instant in [0 'days, 100 'days]"
       ~rate:"if t >= tau + 1 'months then 0.5 else 1.0" ())

let test_tp_refuse_anchor_base () =
  let src = tp_model ~to_:"last_obs + 6 'months" () in
  tp_expect ~code:"E321"
    ~message:"calendar duration `6 'months` in `simulate { to }` cannot move \
              `last_obs`, an observation anchor, whose date is known only when the \
              model runs"
    ~hint:(tp_runtime_hint "`183 'days` (≈ 6 'months)")
    src;
  (* One mistake, one diagnostic: no E401 / E100 / E602 cascade (§10). *)
  List.iter (fun code -> tp_expect_no ~code src) ["E401"; "E100"; "E602"]

(* Without an origin there is no calendar: the same spellings compile, with the
   average month (archived typed-time proposal §1.1). *)
let test_tp_unanchored_unchanged () =
  let m = compile_expect_ok (tp_model ~origin:None ~to_:"2 'years"
      ~extra:"interventions { b : add(S, 10) at [6 'months] }" ()) in
  Alcotest.(check (float 1e-9)) "t_end = 2 average years" 730.485 m.Ir.simulation.Ir.t_end;
  (match m.Ir.interventions with
   | [iv] ->
     (match iv.Ir.fire with
      | Ir.Scheduled (Ir.AtTimes [t])
      | Ir.Scheduled (Ir.AtTimesExpr [Ir.UnitLiteral { value = t; _ }]) ->
        Alcotest.(check (float 1e-9)) "at = 6 average months" 182.62125 t
      | _ -> Alcotest.fail "expected one scheduled at-time")
   | _ -> Alcotest.fail "expected one intervention")

(* gh#1128: a bare number as `value_at`'s time draws W325, as an `at [...]`
   entry does. *)
let test_tp_value_at_bare_w325 () =
  let d = expect_diag ~code:"W325" (tp_model ~extra:"quantities { q = value_at(I, 60) }" ()) in
  Alcotest.(check string) "message"
    "`value_at(…, 60)` in quantity 'q' is a bare number in a time position with \
     `origin = date(...)` declared — interpreted as internal-time units from origin"
    d.message

(* gh#1129: instant arithmetic in `simulate { to }`, a scenario's `to` and an
   output `at`, as in an intervention `at [...]` list. *)
let test_tp_instant_arithmetic_simulate_to () =
  let m = compile_expect_ok (tp_model ~to_:"origin + 90 'days" ()) in
  Alcotest.(check (float 1e-9)) "t_end" 90.0 m.Ir.simulation.Ir.t_end

let test_tp_instant_arithmetic_scenario_to () =
  let m = compile_expect_ok (tp_model
      ~extra:"scenarios { late { simulate { to = date(\"2020-03-01\") + 7 'days } } }" ()) in
  match m.Ir.presets with
  | [p] -> Alcotest.(check (option (float 1e-9))) "preset t_end" (Some 67.0) p.Ir.preset_t_end
  | _ -> Alcotest.fail "expected one preset"

let test_tp_instant_arithmetic_output_at () =
  let m = compile_expect_ok (tp_model
      ~extra:"output { trajectories { at = [date(\"2020-03-01\") + 7 'days] } }" ()) in
  match m.Ir.output.Ir.times with
  | Ir.OutAtTimes ts -> Alcotest.(check (list (float 1e-9))) "at" [67.0] ts
  | _ -> Alcotest.fail "expected an at-list output schedule"

let test_tp_output_at_date_range () =
  let m = compile_expect_ok (tp_model
      ~extra:"output { trajectories { at = [date_range(origin, count = 3, calendar_months = 1)] } }" ()) in
  match m.Ir.output.Ir.times with
  (* `count = 3` is three steps after the start: four dates. *)
  | Ir.OutAtTimes ts -> Alcotest.(check (list (float 1e-9))) "at" [0.0; 31.0; 60.0; 91.0] ts
  | _ -> Alcotest.fail "expected an at-list output schedule"

(* E322's hint names the one-step calendar rule, `date_range(...,
   calendar_months = k)` and a fixed cadence in days. *)
let test_tp_cadence_hint () =
  tp_expect ~code:"E322"
    ~message:"calendar duration `1 'months` in recurring schedule `every = ...`"
    ~hint:"the one-step calendar rule resolves one calendar step to a date, not a \
           repeating schedule: a calendar cadence counts whole months from its \
           start, which one fixed step cannot represent. List the calendar dates \
           instead, with `date_range(<start>, <end>, calendar_months = 1)` in an \
           `at` list, or write a fixed cadence: `every = 30 'days` (≈ 1 'months)."
    (tp_model ~extra:"output { trajectories { every = 1 'months } }" ())

(* E320's hint recommends the unit literal, which under an origin means the
   calendar date (proposal §4.7). *)
let test_tp_e320_hint () =
  let src = {|
time_unit = 'months
origin = date("1891-01-01")
compartments { S, I, R }
parameters { beta : rate  gamma : rate }
transitions {
  infection : S --> I @ beta * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
init { S = 990  I = 10 }
simulate { from = 0  to = 600 }
|} in
  let ds = tp_diags src in
  match List.find_opt (fun (d : Diagnostics.diagnostic) -> d.code = "E320") ds with
  | None -> Alcotest.failf "expected E320; got:\n%s" (tp_show ds)
  | Some d ->
    let h = Option.value d.hint ~default:"" in
    List.iter (fun needle ->
      if not (contains_substring ~needle h) then
        Alcotest.failf "E320 hint lacks %S:\n%s" needle h)
      ["Annotate each with a unit literal (`to = 600 'months` is the date 600 \
        calendar months after the origin, by the one-step calendar rule) or a \
        date literal (`to = date(\"1940-12-01\")`) to preserve intent."];
    if contains_substring ~needle:"is refused (E321)" h then
      Alcotest.failf "E320 hint still says `600 'months` is refused:\n%s" h

(* A prior's scale is a length and keeps the average month. *)
let test_tp_instant_prior_scale_is_length () =
  tp_expect_no ~code:"E321"
    (tp_model ~params:"tau : instant ~ normal(mu = 100 'days, sigma = 1 'months)" ())

let stage_1a_tests = [
  "t - 1 'months refused (run-time base)", test_tp_refuse_t_offset_months;
  "t >= tau + 1 'months refused (run-time base)", test_tp_refuse_runtime_param_base;
  "last_obs + 6 'months refused once (run-time base)", test_tp_refuse_anchor_base;
  "unanchored spellings keep the average", test_tp_unanchored_unchanged;
  "instant prior scale keeps the average", test_tp_instant_prior_scale_is_length;
  "value_at(I, 60) draws W325 (gh#1128)", test_tp_value_at_bare_w325;
  "simulate to = origin + 90 'days is 90 (gh#1129)", test_tp_instant_arithmetic_simulate_to;
  "scenario to = date + 7 'days is 67 (gh#1129)", test_tp_instant_arithmetic_scenario_to;
  "output at = [date + 7 'days] is 67 (gh#1129)", test_tp_instant_arithmetic_output_at;
  "output at splices date_range", test_tp_output_at_date_range;
  "E322 hint names the rule and date_range", test_tp_cadence_hint;
  "E320 hint names the unit literal's calendar meaning", test_tp_e320_hint;
]

(* ── Stage 1b: the one-step calendar rule (docs/dev/proposals/
   2026-11-16-calendar-durations-by-position.md, §3.4 and §8 Stage 1b) ──────── *)

(* A compile-time IR time folded to a number. *)
let rec ob_fold (e : Ir.expr) : float =
  match e with
  | Ir.Const f | Ir.UnitLiteral { value = f; _ } -> f
  | Ir.UnOp { op = Ir.Neg; arg } -> -. ob_fold arg
  | Ir.BinOp { op = Ir.Add; left; right } -> ob_fold left +. ob_fold right
  | Ir.BinOp { op = Ir.Sub; left; right } -> ob_fold left -. ob_fold right
  | _ -> Alcotest.fail "expected a compile-time time"

(* Projections of the IR, one per kind of date position. *)
let p_t_end (m : Ir.model) = [m.Ir.simulation.Ir.t_end]
let p_t_start (m : Ir.model) = [m.Ir.simulation.Ir.t_start]
let p_preset_t_end (m : Ir.model) = List.filter_map (fun p -> p.Ir.preset_t_end) m.Ir.presets

let p_at (m : Ir.model) =
  List.concat_map (fun (iv : Ir.intervention) ->
    match iv.Ir.fire with
    | Ir.Scheduled (Ir.AtTimes ts) -> ts
    | Ir.Scheduled (Ir.AtTimesExpr es) -> List.map ob_fold es
    | Ir.Scheduled (Ir.Recurring r) -> [r.Ir.start; r.Ir.end_]
    | _ -> []) m.Ir.interventions

let p_output_at (m : Ir.model) =
  match m.Ir.output.Ir.times with Ir.OutAtTimes ts -> ts | _ -> []

let p_forcing (m : Ir.model) =
  List.concat_map (fun (tf : Ir.time_function) ->
    match tf.Ir.kind with
    | Ir.Piecewise p -> List.map ob_fold p.Ir.breakpoints
    | Ir.Interpolated { source = Ir.Knots i; _ } -> List.map ob_fold i.times
    | Ir.BSpline { knots = Ir.Knots_uniform { lower; upper; _ }; _ } ->
      [ob_fold lower; ob_fold upper]
    | Ir.BSpline { knots = Ir.Knots_explicit ks; _ } -> List.map ob_fold ks
    | _ -> []) m.Ir.time_functions

let p_param name (m : Ir.model) =
  match (List.find (fun (p : Ir.parameter) -> p.Ir.name = name) m.Ir.parameters).Ir.value with
  | Ir.Estimated { est_bounds; est_prior; _ } ->
    (match est_bounds with Some (lo, hi) -> [lo; hi] | None -> [])
    @ (match est_prior with Ir.Dist (Ir.Normal_p { mean; _ }) -> [mean] | _ -> [])
  | _ -> []

let p_value_at (m : Ir.model) =
  List.concat_map (fun (q : Ir.quantity) ->
    match q.Ir.q_body with
    | Ir.QBReduced { reduce = Some (Ir.RValue (Ir.VValueAt (Ir.ATime e))); _ } -> [ob_fold e]
    | _ -> []) m.Ir.quantities

(* The operand of every `>=` in the transition rates. *)
let p_rate_ge (m : Ir.model) =
  let rec go (e : Ir.expr) =
    match e with
    | Ir.BinOp { op = Ir.Ge; right; _ } -> [ob_fold right]
    | Ir.BinOp { left; right; _ } -> go left @ go right
    | Ir.UnOp { arg; _ } -> go arg
    | Ir.Cond { pred; then_; else_ } -> go pred @ go then_ @ go else_
    | _ -> []
  in
  List.concat_map (fun (tr : Ir.transition) -> go tr.Ir.rate) m.Ir.transitions

let p_preset_param name (m : Ir.model) =
  List.filter_map (fun p -> List.assoc_opt name p.Ir.preset_params) m.Ir.presets

(* Test 1.b1: the calendar spelling compiles to the value of the explicit form,
   compiled in the same test, and that value is [expected]. *)
let tp_resolves ~proj ~expected ~calendar ~explicit () =
  let got = proj (compile_expect_ok calendar) in
  let want = proj (compile_expect_ok explicit) in
  Alcotest.(check (list (float 0.0))) "the explicit form's value" want got;
  Alcotest.(check (list (float 0.0))) "the calendar date" expected got

(* Each row of §4.1's table, and the other date positions, from origin
   2020-01-01: 182 is 2020-07-01, six calendar months later. *)
let resolution_rows = [
  "simulate to = 2 'years is add_calendar_years(origin, 2)",
  (fun () -> tp_resolves ~proj:p_t_end ~expected:[731.0]
     ~calendar:(tp_model ~to_:"2 'years" ())
     ~explicit:(tp_model ~to_:"add_calendar_years(origin, 2)" ()) ());
  "simulate to = 18 'months is 2021-07-01",
  (fun () -> tp_resolves ~proj:p_t_end ~expected:[547.0]
     ~calendar:(tp_model ~to_:"18 'months" ())
     ~explicit:(tp_model ~to_:"add_calendar_months(origin, 18)" ()) ());
  "simulate to = origin + 2 'years",
  (fun () -> tp_resolves ~proj:p_t_end ~expected:[731.0]
     ~calendar:(tp_model ~to_:"origin + 2 'years" ())
     ~explicit:(tp_model ~to_:"add_calendar_years(origin, 2)" ()) ());
  "simulate from = 6 'months",
  (fun () -> tp_resolves ~proj:p_t_start ~expected:[182.0]
     ~calendar:(tp_model ~from:"6 'months" ())
     ~explicit:(tp_model ~from:"add_calendar_months(origin, 6)" ()) ());
  "scenario to = 30 'months",
  (fun () -> tp_resolves ~proj:p_preset_t_end ~expected:[912.0]
     ~calendar:(tp_model ~extra:"scenarios { late { simulate { to = 30 'months } } }" ())
     ~explicit:(tp_model
                  ~extra:"scenarios { late { simulate { to = add_calendar_months(origin, 30) } } }" ()) ());
  "at [6 'months]",
  (fun () -> tp_resolves ~proj:p_at ~expected:[182.0]
     ~calendar:(tp_model ~extra:"interventions { b : add(S, 10) at [6 'months] }" ())
     ~explicit:(tp_model ~extra:"interventions { b : add(S, 10) at [add_calendar_months(origin, 6)] }" ()) ());
  "at [date(\"2020-03-01\") - 1 'months] is 2020-02-01",
  (fun () -> tp_resolves ~proj:p_at ~expected:[31.0]
     ~calendar:(tp_model ~extra:"interventions { b : add(S, 10) at [date(\"2020-03-01\") - 1 'months] }" ())
     ~explicit:(tp_model
                  ~extra:"interventions { b : add(S, 10) at [add_calendar_months(date(\"2020-03-01\"), -1)] }" ()) ());
  "recurring from = 6 'months",
  (fun () -> tp_resolves ~proj:p_at ~expected:[182.0; 300.0]
     ~calendar:(tp_model
                  ~extra:"interventions { b : add(S, 10) { every = 30 'days  from = 6 'months  to = 300 'days } }" ())
     ~explicit:(tp_model
                  ~extra:"interventions { b : add(S, 10) { every = 30 'days  from = add_calendar_months(origin, 6)  to = 300 'days } }" ()) ());
  "output at = [0 'days, 6 'months]",
  (fun () -> tp_resolves ~proj:p_output_at ~expected:[0.0; 182.0]
     ~calendar:(tp_model ~extra:"output { trajectories { at = [0 'days, 6 'months] } }" ())
     ~explicit:(tp_model ~extra:"output { trajectories { at = [0 'days, add_calendar_months(origin, 6)] } }" ()) ());
  "value_at(I, 6 'months)",
  (fun () -> tp_resolves ~proj:p_value_at ~expected:[182.0]
     ~calendar:(tp_model ~extra:"quantities { q = value_at(I, 6 'months) }" ())
     ~explicit:(tp_model ~extra:"quantities { q = value_at(I, add_calendar_months(origin, 6)) }" ()) ());
  "breakpoints = [6 'months]",
  (fun () -> tp_resolves ~proj:p_forcing ~expected:[182.0]
     ~calendar:(tp_model ~rate:"f(t)"
                  ~extra:"forcing { f : piecewise 'ratio { breakpoints = [6 'months] values = [1.0, 0.5] } }" ())
     ~explicit:(tp_model ~rate:"f(t)"
                  ~extra:"forcing { f : piecewise 'ratio { breakpoints = [add_calendar_months(origin, 6)] values = [1.0, 0.5] } }" ()) ());
  "bspline window = [0 'days, 6 'months]",
  (fun () -> tp_resolves ~proj:p_forcing ~expected:[0.0; 182.0]
     ~calendar:(tp_model ~rate:"f(t)"
                  ~extra:"forcing { f : bspline 'ratio { window = [0 'days, 6 'months] n_basis = 4 \
                          coefs = [1.0, 1.0, 1.0, 1.0] } }" ())
     ~explicit:(tp_model ~rate:"f(t)"
                  ~extra:"forcing { f : bspline 'ratio { window = [0 'days, add_calendar_months(origin, 6)] \
                          n_basis = 4 coefs = [1.0, 1.0, 1.0, 1.0] } }" ()) ());
  "interpolated times = [0 'days, 6 'months]",
  (fun () -> tp_resolves ~proj:p_forcing ~expected:[0.0; 182.0]
     ~calendar:(tp_model ~rate:"f(t)"
                  ~extra:"forcing { f : interpolated 'ratio { times = [0 'days, 6 'months] values = [1.0, 2.0] } }" ())
     ~explicit:(tp_model ~rate:"f(t)"
                  ~extra:"forcing { f : interpolated 'ratio { times = [0 'days, add_calendar_months(origin, 6)] \
                          values = [1.0, 2.0] } }" ()) ());
  "tau : instant in [0 'days, 6 'months]",
  (fun () -> tp_resolves ~proj:(p_param "tau") ~expected:[0.0; 182.0]
     ~calendar:(tp_model ~params:"tau : instant in [0 'days, 6 'months]" ())
     ~explicit:(tp_model ~params:"tau : instant in [0 'days, add_calendar_months(origin, 6)]" ()) ());
  (* `t >= add_calendar_months(origin, 6)` in a rate is E302 (proposal §10:
     the date folds to a dimensionless constant before the dimension check),
     so the explicit form compared against is the day count. *)
  "rate if t >= 6 'months",
  (fun () -> tp_resolves ~proj:p_rate_ge ~expected:[182.0]
     ~calendar:(tp_model ~rate:"if t >= 6 'months then 0.5 else 1.0" ())
     ~explicit:(tp_model ~rate:"if t >= 182 'days then 0.5 else 1.0" ()) ());
  "rate if t + 7 'days >= 6 'months",
  (fun () -> tp_resolves ~proj:p_rate_ge ~expected:[182.0]
     ~calendar:(tp_model ~rate:"if t + 7 'days >= 6 'months then 0.5 else 1.0" ())
     ~explicit:(tp_model ~rate:"if t + 7 'days >= 182 'days then 0.5 else 1.0" ()) ());
  "scenario set of an instant parameter",
  (fun () -> tp_resolves ~proj:(p_preset_param "tau") ~expected:[182.0]
     ~calendar:(tp_model ~params:"tau : instant in [0 'days, 300 'days]"
                  ~extra:"scenarios { s { set = { tau = 6 'months } } }" ())
     ~explicit:(tp_model ~params:"tau : instant in [0 'days, 300 'days]"
                  ~extra:"scenarios { s { set = { tau = add_calendar_months(origin, 6) } } }" ()) ());
  "instant prior location",
  (fun () -> tp_resolves ~proj:(p_param "tau") ~expected:[182.0]
     ~calendar:(tp_model ~params:"tau : instant ~ normal(mu = 6 'months, sigma = 10 'days)" ())
     ~explicit:(tp_model ~params:"tau : instant ~ normal(mu = 182 'days, sigma = 10 'days)" ()) ());
  "simulate to = 1.5 'years is 18 whole months (decision A)",
  (fun () -> tp_resolves ~proj:p_t_end ~expected:[547.0]
     ~calendar:(tp_model ~to_:"1.5 'years" ())
     ~explicit:(tp_model ~to_:"add_calendar_months(origin, 18)" ()) ());
  "1 'years + 6 'months is one step of 18 months",
  (fun () -> tp_resolves ~proj:p_t_end ~expected:[547.0]
     ~calendar:(tp_model ~to_:"1 'years + 6 'months" ())
     ~explicit:(tp_model ~to_:"add_calendar_months(origin, 18)" ()) ());
  "origin + (6 'months + 6 'months) is one step of 12",
  (fun () -> tp_resolves ~proj:p_t_end ~expected:[366.0]
     ~calendar:(tp_model ~to_:"origin + (6 'months + 6 'months)" ())
     ~explicit:(tp_model ~to_:"add_calendar_months(origin, 12)" ()) ());
  "a let of a duration resolves where it moves a date",
  (fun () -> tp_resolves ~proj:p_at ~expected:[182.0]
     ~calendar:(tp_model ~extra:"let d = 6 'months\n\
                                 interventions { b : add(S, 10) at [origin + d] }" ())
     ~explicit:(tp_model ~extra:"interventions { b : add(S, 10) at [add_calendar_months(origin, 6)] }" ()) ());
  "a let of a date is a known base",
  (fun () -> tp_resolves ~proj:p_at ~expected:[59.0]
     ~calendar:(tp_model ~extra:"let d0 = date(\"2020-01-31\")\n\
                                 interventions { b : add(S, 10) at [d0 + 1 'months] }" ())
     ~explicit:(tp_model
                  ~extra:"interventions { b : add(S, 10) at [add_calendar_months(date(\"2020-01-31\"), 1)] }" ()) ());
]

(* Test 1.b1, the timepoints position: judged, and the model compiles (the block
   is dropped, §10). *)
let test_tp_timepoints_resolve () =
  tp_expect_no ~code:"E321" (tp_model ~extra:"timepoints { peak = origin + 6 'months }" ())

(* A `let` whose body moves an instant by a calendar duration is refused at
   the `let` (an ordinary expression, not a date position), and once; a
   date position that uses it does not report it again. *)
let test_tp_let_reported_once () =
  let count src = List.length (List.filter (fun (d : Diagnostics.diagnostic) ->
    d.code = "E321") (tp_diags src)) in
  Alcotest.(check int) "instant let: one E321" 1
    (count (tp_model ~extra:"let landmark = origin + 6 'months\n\
                              interventions { b : add(S, 10) at [landmark] }" ()))

(* Test 1.b2: each refusal of §4.1, with its message, note and hint. *)
let tp_expect_note ~code ~message ~note ~hint src =
  let ds = tp_diags src in
  match List.filter (fun (d : Diagnostics.diagnostic) -> d.code = code && d.message = message) ds with
  | [d] ->
    Alcotest.(check (option string)) "note" note d.detail;
    Alcotest.(check (option string)) "hint" (Some hint) d.hint
  | [] -> Alcotest.failf "expected %s %S; got:\n%s" code message (tp_show ds)
  | _ -> Alcotest.failf "%s %S emitted more than once:\n%s" code message (tp_show ds)

let test_tp_refuse_fractional_months () =
  tp_expect_note ~code:"E321"
    ~message:"`0.5 'months` in simulate.to is not a whole number of calendar months"
    ~note:None
    ~hint:"under the one-step calendar rule a month counted from a date is a \
           calendar step, and a calendar step is a whole number of months. Write a \
           whole number of months, or state the offset in days: `15 'days`."
    (tp_model ~to_:"0.5 'months" ())

let test_tp_refuse_mixed () =
  tp_expect_note ~code:"E321"
    ~message:"`date(\"2020-02-26\") + 1 'years + 3 'days` in intervention at-time \
              mixes a calendar step with a number of days, and which comes first \
              changes the date"
    ~note:(Some "from 2020-02-26, a year and then 3 days is 2021-03-01; 3 days and \
                 then a year is 2021-02-28")
    ~hint:"the one-step calendar rule resolves a single calendar step, not one \
           combined with days. Write the order you mean: \
           `add_calendar_years(date(\"2020-02-26\"), 1) + 3 'days` takes the year \
           first; for the days first, write the shifted date: \
           `add_calendar_years(date(\"2020-02-29\"), 1)`."
    (tp_model ~extra:"interventions { b : add(S, 10) at [date(\"2020-02-26\") + 1 'years + 3 'days] }" ())

(* Where the two orders agree from the modeller's base the refusal stands,
   since whether they agree depends on the base; the note shows a base where
   they do not. *)
let test_tp_refuse_mixed_agreeing () =
  tp_expect_note ~code:"E321"
    ~message:"`1 'years + 3 'days` in simulate.to mixes a calendar step with a \
              number of days, and which comes first changes the date"
    ~note:(Some "from 2020-01-01 both orders give 2021-01-04, but from 2020-02-26 a \
                 year and then 3 days is 2021-03-01; 3 days and then a year is 2021-02-28")
    ~hint:"the one-step calendar rule resolves a single calendar step, not one \
           combined with days. Write the order you mean: \
           `add_calendar_years(origin, 1) + 3 'days` takes the year first; for the \
           days first, write the shifted date: `add_calendar_years(date(\"2020-01-04\"), 1)`."
    (tp_model ~to_:"1 'years + 3 'days" ())

let test_tp_refuse_two_steps () =
  tp_expect_note ~code:"E321"
    ~message:"`origin + 6 'months + 6 'months` in simulate.to takes two calendar \
              steps, and two steps of 6 months are not one step of 12"
    ~note:(Some "from 2020-01-01 both give 2021-01-01, but from 2020-08-31 two steps \
                 give 2021-08-28 and one step gives 2021-08-31")
    ~hint:"the one-step calendar rule resolves a single calendar step. Write one \
           step, `origin + 12 'months`, or nest the steps you mean: \
           `add_calendar_months(add_calendar_months(origin, 6), 6)`."
    (tp_model ~to_:"origin + 6 'months + 6 'months" ())

let test_tp_refuse_two_steps_from_date () =
  tp_expect_note ~code:"E321"
    ~message:"`date(\"2020-08-31\") + 6 'months + 6 'months` in intervention at-time \
              takes two calendar steps, and two steps of 6 months are not one step of 12"
    ~note:(Some "from 2020-08-31 two steps give 2021-08-28 and one step gives 2021-08-31")
    ~hint:"the one-step calendar rule resolves a single calendar step. Write one \
           step, `date(\"2020-08-31\") + 12 'months`, or nest the steps you mean: \
           `add_calendar_months(add_calendar_months(date(\"2020-08-31\"), 6), 6)`."
    (tp_model ~extra:"interventions { b : add(S, 10) at [date(\"2020-08-31\") + 6 'months + 6 'months] }" ())

(* A calendar step on a base that is already a calendar step is two steps. *)
let test_tp_refuse_step_on_stepped () =
  tp_expect_note ~code:"E321"
    ~message:"`add_calendar_months(origin, 6) + 1 'months` in simulate.to takes two \
              calendar steps, and steps of 6 and 1 months are not one step of 7"
    ~note:(Some "from 2020-01-01 both give 2020-08-01, but from 2020-08-31 two steps \
                 give 2021-03-28 and one step gives 2021-03-31")
    ~hint:"the one-step calendar rule resolves a single calendar step. Write one \
           step, `origin + 7 'months`, or nest the steps you mean: \
           `add_calendar_months(add_calendar_months(origin, 6), 1)`."
    (tp_model ~to_:"add_calendar_months(origin, 6) + 1 'months" ())

(* A calendar duration the rule cannot read as one step at all. *)
let test_tp_refuse_not_one_step () =
  tp_expect ~code:"E321"
    ~message:"calendar duration `1 'months` in intervention at-time is not one \
              calendar step from a date the compiler knows"
    ~hint:"the one-step calendar rule resolves `d + k 'months` with `d` a date known \
           when the model compiles and `k` a whole number. Write each calendar step \
           with `add_calendar_months(d, n)` or `add_calendar_years(d, n)`, or state \
           the offset as a fixed span in 'days or 'weeks."
    (tp_model ~params:"k : real in [0.0, 3.0]"
       ~extra:"interventions { b : add(S, 10) at [origin + k * 1 'months] }" ())

(* Test 1.b3: unanchored, every row that names neither `origin` nor a date
   keeps the average value (the rule is vacuous). *)
let test_tp_unanchored_average_rows () =
  let un = tp_model ~origin:None in
  let check what proj expected src =
    Alcotest.(check (list (float 1e-9))) what expected (proj (compile_expect_ok src)) in
  check "to = 2 'years" p_t_end [730.485] (un ~to_:"2 'years" ());
  check "to = 18 'months" p_t_end [547.86375] (un ~to_:"18 'months" ());
  check "to = 1.5 'years" p_t_end [547.86375] (un ~to_:"1.5 'years" ());
  check "from = 6 'months" p_t_start [182.62125] (un ~from:"6 'months" ~to_:"730 'days" ());
  check "scenario to = 30 'months" p_preset_t_end [913.10625]
    (un ~to_:"730 'days" ~extra:"scenarios { late { simulate { to = 30 'months } } }" ());
  check "at [6 'months]" p_at [182.62125]
    (un ~to_:"730 'days" ~extra:"interventions { b : add(S, 10) at [6 'months] }" ());
  check "value_at(I, 6 'months)" p_value_at [182.62125]
    (un ~to_:"730 'days" ~extra:"quantities { q = value_at(I, 6 'months) }" ());
  check "breakpoints = [6 'months]" p_forcing [182.62125]
    (un ~to_:"730 'days" ~rate:"f(t)"
       ~extra:"forcing { f : piecewise 'ratio { breakpoints = [6 'months] values = [1.0, 0.5] } }" ());
  check "tau bounds" (p_param "tau") [0.0; 182.62125]
    (un ~to_:"730 'days" ~params:"tau : instant in [0 'days, 6 'months]" ());
  check "t >= 6 'months" p_rate_ge [182.62125]
    (un ~to_:"730 'days" ~rate:"if t >= 6 'months then 0.5 else 1.0" ())

(* Test 1.b5: W327 fires on the literal nested round trip. *)
let test_tp_w327_round_trip () =
  ignore (expect_diag ~code:"W327"
            (tp_model ~extra:"interventions { b : add(S, 10) \
                              at [add_calendar_months(add_calendar_months(origin, 1), -1)] }" ()))

(* The time since or until an instant compared with a duration:
   `t - X ⋈ D` is `t ⋈ X + D`, and `X - t ⋈ D` (or
   `-(t - X) ⋈ D`) is `t ⋈' X - D`. From a base known only at run time the
   calendar step is refused as `t >= tau + 6 'months` is; from a date the
   compiler knows it is one step from that date. *)
let tau_runtime_refusal src =
  tp_expect ~code:"E321"
    ~message:"calendar duration `6 'months` in a comparison with `t` cannot move \
              `tau`, an instant parameter, whose date is known only when the model runs"
    ~hint:(tp_runtime_hint "`183 'days` (≈ 6 'months)")
    (tp_model ~params:"tau : instant in [0 'days, 100 'days]"
       ~rate:(src ^ " then 0.5 else 1.0") ())

(* The calendar spelling and the explicit form of one schedule compile to the
   same IR (so the same run identity), not only to
   the same value: `at [6 'months]` is `at_times [182]`, as
   `at [add_calendar_months(origin, 6)]` is, and a breakpoint is the same
   constant. *)
let test_tp_same_ir_as_explicit () =
  let fire src = List.map (fun (iv : Ir.intervention) -> iv.Ir.fire)
      (compile_expect_ok src).Ir.interventions in
  let at e = tp_model ~extra:(Printf.sprintf "interventions { b : add(S, 10) at [%s] }" e) () in
  if fire (at "6 'months") <> fire (at "add_calendar_months(origin, 6)") then
    Alcotest.fail "at [6 'months] and at [add_calendar_months(origin, 6)] lower differently";
  (match fire (at "6 'months") with
   | [Ir.Scheduled (Ir.AtTimes [182.0])] -> ()
   | _ -> Alcotest.fail "expected at_times [182]");
  let bps e = List.map (fun (tf : Ir.time_function) -> tf.Ir.kind)
      (compile_expect_ok (tp_model ~rate:"f(t)"
         ~extra:(Printf.sprintf "forcing { f : piecewise 'ratio { breakpoints = [%s] values = [1.0, 0.5] } }" e) ()))
      .Ir.time_functions in
  if bps "6 'months" <> bps "add_calendar_months(origin, 6)" then
    Alcotest.fail "breakpoints = [6 'months] and its explicit form lower differently"

let elapsed_rows = [
  "t - tau >= 6 'months refused (run-time base)",
  (fun () -> tau_runtime_refusal "if t - tau >= 6 'months");
  "6 'months <= t - tau refused (run-time base)",
  (fun () -> tau_runtime_refusal "if 6 'months <= t - tau");
  "tau - t <= 6 'months refused (run-time base)",
  (fun () -> tau_runtime_refusal "if tau - t <= 6 'months");
  "-(tau - t) >= 6 'months refused (run-time base)",
  (fun () -> tau_runtime_refusal "if -(tau - t) >= 6 'months");
  "-(t - tau) <= 6 'months refused (run-time base)",
  (fun () -> tau_runtime_refusal "if -(t - tau) <= 6 'months");
  "t - date >= 1 'months is one step from the date",
  (fun () -> tp_resolves ~proj:p_rate_ge ~expected:[59.0]
     ~calendar:(tp_model ~rate:"if t - date(\"2020-01-31\") >= 1 'months then 0.5 else 1.0" ())
     ~explicit:(tp_model ~rate:"if t >= 59 'days then 0.5 else 1.0" ()) ());
  "date - t <= 1 'months is one step back from the date",
  (fun () -> tp_resolves ~proj:p_rate_ge ~expected:[59.0]
     ~calendar:(tp_model ~rate:"if date(\"2020-03-31\") - t <= 1 'months then 0.5 else 1.0" ())
     ~explicit:(tp_model ~rate:"if t >= 59 'days then 0.5 else 1.0" ()) ());
  "-(date - t) >= 1 'months is one step from the date",
  (fun () -> tp_resolves ~proj:p_rate_ge ~expected:[59.0]
     ~calendar:(tp_model ~rate:"if -(date(\"2020-01-31\") - t) >= 1 'months then 0.5 else 1.0" ())
     ~explicit:(tp_model ~rate:"if t >= 59 'days then 0.5 else 1.0" ()) ());
  (* Guards: a duration subtracted from `t` still shifts `t`, and without an
     origin there is no calendar. *)
  "guard: t - 7 'days >= 6 'months compares with the date 2020-07-01",
  (fun () -> tp_resolves ~proj:p_rate_ge ~expected:[182.0]
     ~calendar:(tp_model ~rate:"if t - 7 'days >= 6 'months then 0.5 else 1.0" ())
     ~explicit:(tp_model ~rate:"if t - 7 'days >= 182 'days then 0.5 else 1.0" ()) ());
  "guard: unanchored t - tau >= 6 'months keeps the average",
  (fun () ->
     let m = compile_expect_ok (tp_model ~origin:None ~to_:"730 'days"
         ~params:"tau : instant in [0 'days, 100 'days]"
         ~rate:"if t - tau >= 6 'months then 0.5 else 1.0" ()) in
     Alcotest.(check (list (float 1e-9))) "average month" [182.62125] (p_rate_ge m));
]

let stage_1b_tests =
  resolution_rows @ elapsed_rows @ [
  "timepoints origin + 6 'months resolves", test_tp_timepoints_resolve;
  "a resolved step lowers to the explicit form's IR", test_tp_same_ir_as_explicit;
  "a calendar instant let is reported once", test_tp_let_reported_once;
  "fractional months refused", test_tp_refuse_fractional_months;
  "months mixed with days refused, both orders in the note", test_tp_refuse_mixed;
  "months mixed with days refused where the orders agree", test_tp_refuse_mixed_agreeing;
  "two calendar steps refused, a disagreeing base in the note", test_tp_refuse_two_steps;
  "two calendar steps from a date refused", test_tp_refuse_two_steps_from_date;
  "a step on an add_calendar_months base refused", test_tp_refuse_step_on_stepped;
  "a calendar duration that is not one step refused", test_tp_refuse_not_one_step;
  "unanchored rows keep the average", test_tp_unanchored_average_rows;
  "W327 still fires on the nested round trip", test_tp_w327_round_trip;
]

(* ── gh#1200: a constant `at [...]` entry is a constant whatever its spelling ──

   An intervention's `at [...]` list is emitted as `Ir.AtTimes` when every
   entry is known at compile time and as `Ir.AtTimesExpr` only when an entry
   depends on a parameter. A unit literal (`10 'days`) and instant arithmetic
   closed over the origin (`origin + 2 'weeks`) are compile-time constants; the
   exact-alignment timeline refuses `AtTimesExpr`, so emitting them as
   parametric made `camdl pfilter` refuse a model whose bare-number spelling
   it runs. *)

let at1200_src ?(origin = None) ?(unit_ = "days") ?(params = "") ~at () =
  Printf.sprintf {|
time_unit = '%s
%s
compartments { S, I, R }
parameters {
  beta  : rate in [0.1, 2.0]
  gamma : rate in [0.05, 0.5]
  %s
}
transitions {
  infection : S --> I @ beta * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
init { S = 990  I = 10 }
interventions {
  sia : transfer(fraction = 0.5, from = S, to = R) at [%s]
}
simulate { from = %s  to = %s }
|}
    unit_
    (match origin with Some o -> Printf.sprintf "origin = date(%S)" o | None -> "")
    params at
    (match origin with Some _ -> "origin" | None -> "0 'days")
    (match origin with Some _ -> "origin + 60 'days" | None -> "60 'days")

let check_at_times name expected ts =
  Alcotest.(check (list (float 1e-9))) name expected ts

let test_gh1200_unit_literal_at_is_constant () =
  check_at_times "at [10 'days] -> AtTimes [10]" [10.0]
    (at_times_of_first_intervention (at1200_src ~at:"10 'days" ()))

let test_gh1200_unit_literal_converts_to_model_time () =
  check_at_times "14 'days, 3 'weeks under 'weeks -> AtTimes [2; 3]" [2.0; 3.0]
    (at_times_of_first_intervention
       (at1200_src ~unit_:"weeks" ~at:"14 'days, 3 'weeks" ()))

let test_gh1200_dated_entries_are_constant () =
  check_at_times "origin + 2 'weeks, a date -> AtTimes [14; 31]" [14.0; 31.0]
    (at_times_of_first_intervention
       (at1200_src ~origin:(Some "2020-01-01")
          ~at:"origin + 2 'weeks, date(\"2020-02-01\")" ()))

let test_gh1200_parametric_entry_stays_expr () =
  let m = compile_expect_ok
      (at1200_src ~params:"tau : instant in [1 'days, 30 'days]"
         ~at:"10 'days, tau" ()) in
  match (List.hd m.Ir.interventions).Ir.fire with
  | Ir.Scheduled (Ir.AtTimesExpr [_; Ir.Param _]) -> ()
  | Ir.Scheduled (Ir.AtTimesExpr es) ->
    Alcotest.failf "expected [<const>; Param tau], got %d entries" (List.length es)
  | _ -> Alcotest.fail "a parameter-dependent at-list must stay AtTimesExpr"

(* Emitting a constant as a number must not skip the dimension check the
   expression form gets: `10 'per_day` is not a time. *)
let test_gh1200_wrong_unit_still_e315 () =
  with_dim_check_enabled @@ fun () ->
  compile_expect_error_code ~code:"E315" ~contains:"intervention 'sia' time"
    (at1200_src ~at:"10 'per_day" ());
  compile_expect_error_code ~code:"E315" ~contains:"intervention 'sia' time"
    (at1200_src ~at:"2 'days * 3 'days" ())

(* The cases the dimension calculus of the one compile-time folder decides:
   a bare number added to a time is a time; a ratio of times is not; two
   units that disagree in a sum are not. *)
let test_gh1200_time_plus_bare_number_is_constant () =
  check_at_times "10 'days + 5 -> AtTimes [15]" [15.0]
    (at_times_of_first_intervention (at1200_src ~at:"10 'days + 5" ()))

let test_gh1200_ratio_of_times_is_e315 () =
  with_dim_check_enabled @@ fun () ->
  compile_expect_error_code ~code:"E315" ~contains:"intervention 'sia' time"
    (at1200_src ~at:"(20 'days) / (2 'days)" ())

let test_gh1200_mixed_units_not_folded () =
  (* Not emitted as a number: the dimension checker sees the expression. *)
  with_dim_check_enabled @@ fun () ->
  match Compiler.compile ~name:"gh1200_mixed" (at1200_src ~at:"10 'days + 1 'per_day" ()) with
  | Ok _ -> Alcotest.fail "`10 'days + 1 'per_day` must not compile"
  | Error _ -> ()

(* [fold_closed_ir] is the value projection of the folder and keeps its
   value whatever the dimension; only [closed_time_value] filters. *)
let test_gh1200_fold_closed_ir_value_unchanged () =
  let mixed = Ir.BinOp { op = Ir.Add;
    left = Ir.UnitLiteral { value = 10.0; dim_p = 0; dim_t = 1; unit = "days" };
    right = Ir.UnitLiteral { value = 1.0; dim_p = 0; dim_t = -1; unit = "per_day" } } in
  Alcotest.(check (option (float 1e-12))) "fold_closed_ir" (Some 11.0)
    (Expander.fold_closed_ir mixed);
  Alcotest.(check (option (float 1e-12))) "closed_time_value" None
    (Expander.closed_time_value mixed);
  let ratio = Ir.BinOp { op = Ir.Div;
    left = Ir.UnitLiteral { value = 20.0; dim_p = 0; dim_t = 1; unit = "days" };
    right = Ir.UnitLiteral { value = 2.0; dim_p = 0; dim_t = 1; unit = "days" } } in
  Alcotest.(check (option (float 1e-12))) "ratio value" (Some 10.0)
    (Expander.fold_closed_ir ratio);
  Alcotest.(check (option (float 1e-12))) "ratio is not a time" None
    (Expander.closed_time_value ratio)

let gh1200_tests = [
  "a time plus a bare number is a constant", test_gh1200_time_plus_bare_number_is_constant;
  "a ratio of times is E315", test_gh1200_ratio_of_times_is_e315;
  "two disagreeing units are not folded", test_gh1200_mixed_units_not_folded;
  "fold_closed_ir keeps its value; closed_time_value filters",
    test_gh1200_fold_closed_ir_value_unchanged;
  "a constant with a non-time unit is still E315", test_gh1200_wrong_unit_still_e315;
  "at [10 'days] is emitted as AtTimes", test_gh1200_unit_literal_at_is_constant;
  "a unit literal converts to the model time unit",
    test_gh1200_unit_literal_converts_to_model_time;
  "origin arithmetic and date() are emitted as AtTimes",
    test_gh1200_dated_entries_are_constant;
  "a parameter-dependent entry stays AtTimesExpr",
    test_gh1200_parametric_entry_stays_expr;
]

(* ── gh#1243: a folded instant's unit literals are checked whatever else it names ──

   The instants folded to a number at compile time (`simulate { from, to }`, a
   scenario's `to`, a recurring schedule's `from` and `to`, output and emit
   `at` entries) were unit-checked from the AST, where a name such as `origin`
   leaves the sum undecided, and then folded whatever the dimension: under an
   origin `to = origin + 10 'per_day` compiled to `t_end = 10`. They are
   decided by the dimension of the resolved IR, as an intervention's
   `at [...]` entry is (gh#1200). One slot per position; every other slot
   holds an accepted value. *)

let i1243_src ?(sim_from = "origin") ?(sim_to = "origin + 100 'days")
    ?(scen_to = "origin + 50 'days") ?(rec_from = "origin + 5 'days")
    ?(rec_to = "origin + 90 'days") ?(out_at = "origin + 3 'days")
    ?(emit_at = "origin + 4 'days") () =
  Printf.sprintf {|
time_unit = 'days
origin = date("2020-01-01")
compartments { S, I, R }
parameters {
  beta  : rate in [0.1, 2.0]
  gamma : rate in [0.05, 0.5]
  rho   : probability in [0.01, 1.0]
}
transitions {
  infection : S --> I @ beta * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
init { S = 990  I = 10 }
interventions {
  boost : transfer(fraction = 0.1, from = R, to = S) { every = 30 'days  from = %s  to = %s }
}
observations {
  cases {
    columns       { time : time, cases : count }
    covers        = closing_at(time, 1 'days)
    projected     = incidence(recovery)
    emit_schedule = at [%s]
    cases         ~ poisson(rate = rho * projected)
  }
}
scenarios {
  short { simulate { to = %s } }
}
simulate { from = %s  to = %s }
output { trajectories { at = [%s] } }
|} rec_from rec_to emit_at scen_to sim_from sim_to out_at

let rate_unit = "origin + 10 'per_day"
let mixed_units = "origin + 1 'days + 1 'per_day"

(* Each position, with a rate unit and with disagreeing units in a sum. *)
let i1243_refused ~what mk () =
  compile_expect_error_code ~code:"E315" ~contains:(what ^ " must be a time")
    (mk rate_unit);
  compile_expect_error_code ~code:"E315" ~contains:"unit literals disagree"
    (mk mixed_units)

let test_gh1243_simulate_from =
  i1243_refused ~what:"`simulate.from`" (fun v -> i1243_src ~sim_from:v ())
let test_gh1243_simulate_to =
  i1243_refused ~what:"`simulate.to`" (fun v -> i1243_src ~sim_to:v ())
let test_gh1243_scenario_to =
  i1243_refused ~what:"a scenario's `to`" (fun v -> i1243_src ~scen_to:v ())
let test_gh1243_schedule_from =
  i1243_refused ~what:"a schedule's `from`" (fun v -> i1243_src ~rec_from:v ())
let test_gh1243_schedule_to =
  i1243_refused ~what:"a schedule's `to`" (fun v -> i1243_src ~rec_to:v ())
let test_gh1243_output_at =
  i1243_refused ~what:"an output time" (fun v -> i1243_src ~out_at:v ())
let test_gh1243_emit_at =
  i1243_refused ~what:"an emit time" (fun v -> i1243_src ~emit_at:v ())

(* A date in place of `origin` takes the same route. *)
let test_gh1243_date_base () =
  compile_expect_error_code ~code:"E315" ~contains:"`simulate.to` must be a time"
    (i1243_src ~sim_to:"date(\"2020-03-01\") + 1 'per_day" ())

(* The values the accepted spellings compile to, in every position. *)
let i1243_values src =
  let m = compile_expect_ok src in
  let sim = m.Ir.simulation in
  let rec_ = match (List.hd m.Ir.interventions).Ir.fire with
    | Ir.Scheduled (Ir.Recurring { start; end_; _ }) -> [start; end_]
    | _ -> Alcotest.fail "expected a recurring schedule" in
  let scen = match (find_scenario m "short").Ir.preset_t_end with
    | Some v -> [v] | None -> Alcotest.fail "expected a scenario t_end" in
  let out = match m.Ir.output.Ir.times with
    | Ir.OutAtTimes ts -> ts | _ -> Alcotest.fail "expected OutAtTimes" in
  let emit = match (List.hd m.Ir.observations).Ir.emit_schedule with
    | Some (Ir.ObsAtTimes ts) -> ts | _ -> Alcotest.fail "expected ObsAtTimes" in
  [sim.Ir.t_start; sim.Ir.t_end] @ scen @ rec_ @ out @ emit

let test_gh1243_accepted_unchanged () =
  let check name expected src =
    Alcotest.(check (list (float 1e-9))) name expected (i1243_values src) in
  check "origin + time units" [0.0; 100.0; 50.0; 5.0; 90.0; 3.0; 4.0]
    (i1243_src ());
  check "a date plus weeks, origin plus weeks, a product"
    [7.0; 182.0; 50.0; 14.0; 90.0; 3.0; 4.0]
    (i1243_src ~sim_from:"origin + 1 'weeks"
       ~sim_to:"date(\"2020-01-01\") + 26 'weeks"
       ~rec_from:"origin + 2 * 7 'days" ());
  check "one calendar step from the origin"
    [0.0; 91.0; 31.0; 5.0; 60.0; 31.0; 60.0]
    (i1243_src ~sim_to:"origin + 3 'months" ~scen_to:"origin + 1 'months"
       ~rec_to:"origin + 2 'months" ~out_at:"origin + 1 'months"
       ~emit_at:"origin + 2 'months" ());
  check "bare durations and dates; date_range in an at-list"
    [0.0; 100.0; 50.0; 5.0; 90.0; 0.0; 31.0; 60.0; 4.0]
    (i1243_src ~sim_to:"100 'days" ~scen_to:"date(\"2020-02-20\")"
       ~rec_from:"5" ~rec_to:"90 'days"
       ~out_at:"date_range(origin, count = 2, calendar_months = 1)" ())

(* The anchored instants (`last_obs + …`) decide their offset's dimension in
   [classify_anchor], from the offset alone: anything but a time is E335 at
   the position, with or without an origin. Pinned beside the folded instants
   of gh#1243, which accepted a non-time unit by another path. *)
let anchored_refused ~what src =
  compile_expect_error_code ~code:"E335" ~contains:what src

let anchored_rate = "last_obs + 4 'per_day"
let anchored_mixed = "last_obs + 4 'days + 1 'per_day"
let anchored_mixed_paren = "last_obs + (4 'days + 1 'per_day)"

let test_gh1243_anchored_simulate_to () =
  List.iter (fun off ->
    anchored_refused ~what:"observation anchor"
      (anchored_horizon_src off);
    anchored_refused ~what:"observation anchor"
      (anchored_horizon_src ~extra:"origin = date(\"2020-01-01\")" off))
    [anchored_rate; anchored_mixed; anchored_mixed_paren];
  anchored_refused ~what:"must be a duration (dimension T)"
    (anchored_horizon_src anchored_rate)

let test_gh1243_anchored_scenario_to () =
  List.iter (fun off ->
    anchored_refused ~what:"observation anchor"
      (anchored_horizon_src ~extra:(Printf.sprintf
         "scenarios { forecast { simulate { to = %s } } }" off) "80 'days"))
    [anchored_rate; anchored_mixed; anchored_mixed_paren]

let test_gh1243_anchored_breakpoint () =
  List.iter (fun off ->
    anchored_refused ~what:"observation anchor"
      (anchored_forcing_src (Printf.sprintf
         "        breakpoints = [30 'days, %s]\n\
         \        values      = [1.0, 0.8, 0.6]" off)))
    [anchored_rate; anchored_mixed; anchored_mixed_paren]

let test_gh1243_anchored_window_end () =
  List.iter (fun off ->
    anchored_refused ~what:"observation anchor"
      (bspline_model (Printf.sprintf {|'per_day {
        window  = [0 'days, %s]
        n_basis = 4
        coefs   = [0.3, 0.4, 0.5, 0.3]
      }|} off)))
    [anchored_rate; anchored_mixed; anchored_mixed_paren]

let gh1243_tests = [
  "an anchored simulate.to with a non-time offset is E335", test_gh1243_anchored_simulate_to;
  "an anchored scenario to with a non-time offset is E335", test_gh1243_anchored_scenario_to;
  "an anchored breakpoint with a non-time offset is E335", test_gh1243_anchored_breakpoint;
  "an anchored window end with a non-time offset is E335", test_gh1243_anchored_window_end;
  "simulate.from: a non-time unit beside origin is E315", test_gh1243_simulate_from;
  "simulate.to: a non-time unit beside origin is E315", test_gh1243_simulate_to;
  "a scenario's to: a non-time unit beside origin is E315", test_gh1243_scenario_to;
  "a schedule's from: a non-time unit beside origin is E315", test_gh1243_schedule_from;
  "a schedule's to: a non-time unit beside origin is E315", test_gh1243_schedule_to;
  "an output at entry: a non-time unit beside origin is E315", test_gh1243_output_at;
  "an emit at entry: a non-time unit beside origin is E315", test_gh1243_emit_at;
  "a non-time unit beside a date is E315", test_gh1243_date_base;
  "accepted instants keep their values", test_gh1243_accepted_unchanged;
]

(* ── gh#1201: a singleton top-level declaration may be written once ──────────

   `time_unit`, `description`, `origin`, `simulate { }`, `output { }` and
   `balance { }` each fill one field of the model. A second one that replaced
   the first without a word would let a stale block above a live one (or a
   second `time_unit`, which rescales every rate) change the run silently.
   The second is E140, located at it, with a related note at the first.
   Repeatable blocks concatenate. *)

(* The base model, one declaration per line from line 2, so a test can name
   the line a declaration it appends sits on. Lines 2-12. *)
let dup1201_base = {|
time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate in [0.1, 2.0]
  gamma : rate in [0.05, 0.5]
}
transitions {
  infection : S --> I @ beta * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
init { S = 990  I = 10 }|}

(* [first] and [second] are appended on lines 13 and 14. *)
let dup1201_src ~first ~second ?(tail = "simulate { from = 0 'days  to = 50 'days }") () =
  Printf.sprintf "%s\n%s\n%s\n%s\n" dup1201_base first second tail

let expect_e140 ~what ~line ~first_line src =
  let ds = tp_diags src in
  match List.filter (fun (d : Diagnostics.diagnostic) -> d.code = "E140") ds with
  | [d] ->
    Alcotest.(check bool) "E140 is an error" true (d.severity = Diagnostics.Error);
    Alcotest.(check string) "message"
      (Printf.sprintf "%s is declared twice" what) d.message;
    Alcotest.(check int) "located at the second declaration" line d.loc.line;
    (match d.related with
     | [(l, label)] ->
       Alcotest.(check int) "related note at the first" first_line l.line;
       Alcotest.(check string) "related label" "first declared here" label
     | _ -> Alcotest.failf "expected one related note, got %d" (List.length d.related));
    Alcotest.(check (option string)) "hint"
      (Some (Printf.sprintf "a model has one %s; delete the one that is out of \
                             date, or merge the two into one" what)) d.hint
  | [] -> Alcotest.failf "expected E140 for %s; got:\n%s" what (tp_show ds)
  | _ -> Alcotest.failf "E140 emitted more than once:\n%s" (tp_show ds)

let test_gh1201_simulate_twice () =
  expect_e140 ~what:"`simulate { }`" ~line:14 ~first_line:13
    (dup1201_src
       ~first:"simulate { from = 0 'days  to = 50 'days }"
       ~second:"simulate { from = 0 'days  to = 300 'days }" ~tail:"" ())

let test_gh1201_time_unit_twice () =
  (* The first `time_unit` is on line 2 of the base. *)
  expect_e140 ~what:"`time_unit`" ~line:13 ~first_line:2
    (dup1201_src ~first:"time_unit = 'weeks" ~second:"" ())

let test_gh1201_description_twice () =
  expect_e140 ~what:"`description`" ~line:14 ~first_line:13
    (dup1201_src ~first:"description = \"first\"" ~second:"description = \"second\"" ())

let test_gh1201_origin_twice () =
  expect_e140 ~what:"`origin`" ~line:14 ~first_line:13
    (dup1201_src ~first:"origin = date(\"2020-01-01\")"
       ~second:"origin = date(\"2021-01-01\")"
       ~tail:"simulate { from = origin  to = origin + 50 'days }" ())

let test_gh1201_output_twice () =
  expect_e140 ~what:"`output { }`" ~line:14 ~first_line:13
    (dup1201_src ~first:"output { trajectories { every = 1 'days } }"
       ~second:"output { trajectories { every = 7 'days } }" ())

let test_gh1201_balance_twice () =
  expect_e140 ~what:"`balance { }`" ~line:14 ~first_line:13
    (dup1201_src ~first:"balance { R = 1000 - S - I }"
       ~second:"balance { R = 1000 - S - I }" ())

(* Repeatable blocks join their entries. *)
let test_gh1201_repeatable_blocks_join () =
  let m = compile_expect_ok
      (dup1201_src ~first:"parameters { mu : rate in [0.0, 0.1] }"
         ~second:"transitions { death : I --> R @ mu * I }" ()) in
  Alcotest.(check int) "three transitions" 3 (List.length m.Ir.transitions);
  tp_expect_no ~code:"E140"
    (dup1201_src ~first:"parameters { mu : rate in [0.0, 0.1] }"
       ~second:"transitions { death : I --> R @ mu * I }" ())

let gh1201_tests = [
  "a second simulate block is E140", test_gh1201_simulate_twice;
  "a second time_unit is E140", test_gh1201_time_unit_twice;
  "a second description is E140", test_gh1201_description_twice;
  "a second origin is E140", test_gh1201_origin_twice;
  "a second output block is E140", test_gh1201_output_twice;
  "a second balance block is E140", test_gh1201_balance_twice;
  "repeatable blocks still join", test_gh1201_repeatable_blocks_join;
]

(* ── gh#1202: a model's `simulate { }` must set `to` ──────────────────────────

   A `simulate { }` block without `to` ran to t = 100 in model time units (100
   days, weeks or years, by `time_unit`), a horizon nobody wrote. It is
   E106, as a scenario's `simulate { }` without `to` is. A model with
   no `simulate` block at all keeps its documented (0, 100) window. *)

let noto1202_src ~sim = Printf.sprintf {|
time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate in [0.1, 2.0]
  gamma : rate in [0.05, 0.5]
}
transitions {
  infection : S --> I @ beta * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
init { S = 990  I = 10 }
%s
|} sim

let noto1202_hint =
  "`to` is the end of the run; write it, e.g. `simulate { from = 0 'days  \
   to = 100 'days }`, or `to = origin + 100 'days` under an origin"

let expect_missing_to ~line src =
  let ds = tp_diags src in
  match List.filter (fun (d : Diagnostics.diagnostic) ->
      d.code = "E106" && d.message = "a `simulate {}` block must set `to`, \
                                      the end of the run") ds with
  | [d] ->
    Alcotest.(check (option string)) "hint" (Some noto1202_hint) d.hint;
    Alcotest.(check int) "located at the block" line d.loc.line
  | [] -> Alcotest.failf "expected E106 for a missing `to`; got:\n%s" (tp_show ds)
  | _ -> Alcotest.failf "E106 emitted more than once:\n%s" (tp_show ds)

let test_gh1202_from_without_to () =
  expect_missing_to ~line:13 (noto1202_src ~sim:"simulate { from = 0 'days }")

let test_gh1202_empty_block () =
  expect_missing_to ~line:13 (noto1202_src ~sim:"simulate { }")

let test_gh1202_dt_only () =
  expect_missing_to ~line:13 (noto1202_src ~sim:"simulate {\n  dt = 0.5 'days\n}")

let test_gh1202_to_given_compiles () =
  let m = compile_expect_ok (noto1202_src ~sim:"simulate { to = 50 'days }") in
  Alcotest.(check (float 1e-9)) "t_end" 50.0 m.Ir.simulation.Ir.t_end

let test_gh1202_no_block_keeps_default () =
  let m = compile_expect_ok (noto1202_src ~sim:"") in
  Alcotest.(check (float 1e-9)) "t_end" 100.0 m.Ir.simulation.Ir.t_end

let gh1202_tests = [
  "simulate { from } without to is E106", test_gh1202_from_without_to;
  "an empty simulate block is E106", test_gh1202_empty_block;
  "simulate { dt } without to is E106", test_gh1202_dt_only;
  "simulate { to } compiles", test_gh1202_to_given_compiles;
  "no simulate block keeps (0, 100)", test_gh1202_no_block_keeps_default;
]

(* ── gh#1211: a cyclic `let` under an origin is E201, not a stack overflow ────

   Time typing classifies a name by following its `let` body. Under an origin
   it runs before the expander's own cycle check, and with no guard it
   recursed until the stack overflowed, reported as an unlocated E001. The
   model without an origin reached the E201 cycle diagnostic. Both must get
   the same located E201. *)

let cyc1211_src ~origin ~lets ~rate = Printf.sprintf {|
time_unit = 'days
%s
compartments { S, I, R }
%s
parameters {
  beta  : rate in [0.1, 2.0]
  gamma : rate in [0.05, 0.5]
}
transitions {
  infection : S --> I @ beta * S * I / (S + I + R) * (%s)
  recovery  : I --> R @ gamma * I
}
init { S = 990  I = 10 }
simulate { from = %s  to = %s }
|}
    (if origin then "origin = date(\"2020-01-01\")" else "")
    lets rate
    (if origin then "origin" else "0 'days")
    (if origin then "origin + 50 'days" else "50 'days")

(* Exactly one E201 with [message], on [line]; no E001. *)
let expect_e201 ~message ~line src =
  match compile_bounded ~name:"gh1211" src with
  | None -> Alcotest.fail "compile did not terminate"
  | Some _ ->
    let ds = tp_diags src in
    if List.exists (fun (d : Diagnostics.diagnostic) -> d.code = "E001") ds then
      Alcotest.failf "expected no E001; got:\n%s" (tp_show ds);
    (match List.filter (fun (d : Diagnostics.diagnostic) -> d.code = "E201") ds with
     | [d] ->
       Alcotest.(check string) "message" message d.message;
       Alcotest.(check int) "located at the let" line d.loc.line
     | [] -> Alcotest.failf "expected E201; got:\n%s" (tp_show ds)
     | _ -> Alcotest.failf "E201 emitted more than once:\n%s" (tp_show ds))

let mutual_lets = "let a = b + 1\nlet b = a + 1"
let mutual_message = "let bindings form a definition cycle: a -> b -> a"

let test_gh1211_mutual_cycle_with_origin () =
  expect_e201 ~message:mutual_message ~line:5
    (cyc1211_src ~origin:true ~lets:mutual_lets ~rate:"a")

(* The same model without an origin, the behaviour the fix matches. *)
let test_gh1211_mutual_cycle_without_origin () =
  expect_e201 ~message:mutual_message ~line:5
    (cyc1211_src ~origin:false ~lets:mutual_lets ~rate:"a")

(* `is_definite_instant` follows lets too; a cycle through instant
   arithmetic reaches it. *)
let test_gh1211_cycle_through_instant_arithmetic () =
  match compile_bounded ~name:"gh1211_instant" (cyc1211_src ~origin:true
      ~lets:"let a = b + 1 'days\nlet b = a - 1 'days"
      ~rate:"if t >= a then 0.5 else 1.0") with
  | None -> Alcotest.fail "compile did not terminate"
  | Some _ ->
    let ds = tp_diags (cyc1211_src ~origin:true
        ~lets:"let a = b + 1 'days\nlet b = a - 1 'days"
        ~rate:"if t >= a then 0.5 else 1.0") in
    if List.exists (fun (d : Diagnostics.diagnostic) -> d.code = "E001") ds then
      Alcotest.failf "expected no E001; got:\n%s" (tp_show ds);
    if not (List.exists (fun (d : Diagnostics.diagnostic) -> d.code = "E201") ds) then
      Alcotest.failf "expected E201; got:\n%s" (tp_show ds)

let gh1211_tests = [
  "a mutual let cycle under an origin is E201", test_gh1211_mutual_cycle_with_origin;
  "the same cycle without an origin is E201", test_gh1211_mutual_cycle_without_origin;
  "a cycle through instant arithmetic is E201", test_gh1211_cycle_through_instant_arithmetic;
]

(* ── Tables, lists, and one file format (2026-11-30 proposal) ────────────────── *)

let tbl_proposal_model ?(origin = "") ?(dims = "patch = [a, b]") ?(tables = "")
    ?(forcing = "") ?(rate = "beta * S[p]") ?(events = "") () =
  Printf.sprintf {|
    time_unit = 'days
    %s
    dimensions { %s }
    compartments { S, I }
    stratify(by = patch)
    parameters { beta : rate in [0.0, 2.0] }
    %s
    %s
    transitions {
      inf[p in patch] : S[p] --> I[p] @ %s
    }
    %s
    init { S[a] = 100  S[b] = 100 }
    simulate { from = 0 'days  to = 60 'days }
  |} origin dims
    (if tables = "" then "" else "tables { " ^ tables ^ " }")
    forcing rate events

let with_temp_tsv ~prefix content f =
  let tmp = Filename.temp_file prefix ".tsv" in
  let oc = open_out_bin tmp in
  output_string oc content;
  close_out oc;
  Fun.protect ~finally:(fun () -> if Sys.file_exists tmp then Sys.remove tmp)
    (fun () -> f tmp)

let find_table_exn (m : Ir.model) name =
  match List.find_opt (fun (t : Ir.table) -> t.Ir.name = name) m.Ir.tables with
  | Some t -> t
  | None -> Alcotest.failf "table '%s' not found in IR" name

let find_intervention_exn (m : Ir.model) name =
  match List.find_opt (fun (iv : Ir.intervention) -> iv.Ir.name = name) m.Ir.interventions with
  | Some iv -> iv
  | None -> Alcotest.failf "intervention '%s' not found in IR" name

(* 1. E128 migration forms and E129 fixed-size cells *)

let test_tbl_e128_migration_forms () =
  (* Old 1-D without kind *)
  compile_expect_error_code ~code:"E128" ~contains:"pop[patch]"
    (tbl_proposal_model ~tables:"pop : patch = [100, 200]" ());
  (* Old cross & star 2-D *)
  compile_expect_error_code ~code:"E128" ~contains:"C[a: patch, b: patch]"
    (tbl_proposal_model ~tables:"C : patch × patch = [[1, 2], [3, 4]]" ());
  compile_expect_error_code ~code:"E128" ~contains:"C[a: patch, b: patch]"
    (tbl_proposal_model ~tables:"C : patch * patch = [[1, 2], [3, 4]]" ());
  (* Old :kind suffix *)
  compile_expect_error_code ~code:"E128" ~contains:"pop[patch] : count"
    (tbl_proposal_model ~tables:"pop : patch : count = [100, 200]" ());
  (* Old unit before `=` *)
  compile_expect_error_code ~code:"E128" ~contains:"dur[patch] : duration 'years"
    (tbl_proposal_model ~tables:"dur : patch 'years = [5, 10]" ());
  (* Old comma-separated multi-name *)
  compile_expect_error_code ~code:"E128" ~contains:"multi-name"
    (tbl_proposal_model ~tables:{|p1, p2 : patch = read("x.tsv")|} ());
  compile_expect_error_code ~code:"E128" ~contains:"multi-name"
    (tbl_proposal_model ~tables:{|p1, p2 : patch : probability = read("x.tsv")|} ());
  (* New bracketed axes missing `: kind` *)
  compile_expect_error_code ~code:"E128" ~contains:"missing its cell kind"
    (tbl_proposal_model ~tables:"pop[patch] = [100, 200]" ())

let test_tbl_e129_fixed_size_cells () =
  compile_expect_error_code ~code:"E129" ~contains:"[6]"
    (tbl_proposal_model ~tables:"coefs[patch] : real[6] = [[1,2,3,4,5,6],[1,2,3,4,5,6]]" ());
  compile_expect_error_code ~code:"E129" ~contains:"[6]"
    (tbl_proposal_model ~tables:"coefs : real[6] = [1,2,3,4,5,6]" ())

(* 2. E380 kind / unit pairing *)

let test_tbl_e380_kind_unit_mismatch () =
  (* Missing required unit on rate and duration *)
  compile_expect_error_code ~code:"E380" ~contains:"rate unit"
    (tbl_proposal_model ~tables:"r[patch] : rate = [0.1, 0.2]" ());
  compile_expect_error_code ~code:"E380" ~contains:"duration unit"
    (tbl_proposal_model ~tables:"d[patch] : duration = [5, 10]" ());
  (* Forbidden unit on count, probability, instant *)
  compile_expect_error_code ~code:"E380" ~contains:"count"
    (tbl_proposal_model ~tables:"n[patch] : count 'count = [10, 20]" ());
  compile_expect_error_code ~code:"E380" ~contains:"probability"
    (tbl_proposal_model ~tables:"pr[patch] : probability 'ratio = [0.1, 0.2]" ());
  compile_expect_error_code ~code:"E380" ~contains:"instant"
    (tbl_proposal_model ~tables:"ts[patch] : instant 'days = [10, 20]" ());
  (* Wrong unit category *)
  compile_expect_error_code ~code:"E380" ~contains:"rate"
    (tbl_proposal_model ~tables:"r[patch] : rate 'years = [0.1, 0.2]" ());
  compile_expect_error_code ~code:"E380" ~contains:"duration"
    (tbl_proposal_model ~tables:"d[patch] : duration 'per_day = [5, 10]" ());
  compile_expect_error_code ~code:"E380" ~contains:"rate"
    (tbl_proposal_model ~tables:"r[patch] : rate 'ratio = [0.1, 0.2]" ());
  compile_expect_error_code ~code:"E380" ~contains:"duration"
    (tbl_proposal_model ~tables:"d[patch] : duration 'count = [5, 10]" ());
  (* Positive controls: positive and real accept optional unit of any category *)
  ignore (compile_expect_ok
    (tbl_proposal_model ~tables:"\
      x1[patch] : positive = [1.0, 2.0]\n\
      x2[patch] : positive 'per_year = [1.0, 2.0]\n\
      x3[patch] : real = [-1.0, 2.0]\n\
      x4[patch] : real 'ratio = [-1.0, 2.0]\n\
      x5[patch] : real 'days = [1.0, 2.0]" ()))

(* 3. E381 axis label rules *)

let test_tbl_e381_axis_label_errors () =
  (* Repeated dimension without distinct labels *)
  compile_expect_error_code ~code:"E381" ~contains:"repeats dimension"
    (tbl_proposal_model ~tables:"C[patch, patch] : positive = [[1, 2], [3, 4]]" ());
  (* Duplicate explicit axis labels *)
  compile_expect_error_code ~code:"E381" ~contains:"repeats axis label"
    (tbl_proposal_model ~dims:"patch = [a, b]  age = [c, d]"
       ~tables:"C[x: patch, x: age] : positive = [[1, 2], [3, 4]]" ());
  (* Axis label collides with table's own name *)
  compile_expect_error_code ~code:"E381" ~contains:"collides"
    (tbl_proposal_model ~tables:"patch[patch] : count = [10, 20]" ());
  (* Repair: giving the axis a distinct label compiles *)
  ignore (compile_expect_ok
    (tbl_proposal_model ~tables:"patch[p: patch] : count = [10, 20]" ()));
  (* Explicit axis label shadows another declared dimension *)
  compile_expect_error_code ~code:"E381" ~contains:"shadows another declared dimension"
    (tbl_proposal_model ~dims:"patch = [a, b]  age = [c, d]"
       ~tables:"w[age: patch] : positive = [1, 2]" ())

(* 4. E382 kind range & non-finite value/default checks *)

let test_tbl_e382_inline_upper_overflow_and_boundaries () =
  (* Probability > 1 *)
  compile_expect_error_code ~code:"E382" ~contains:"probability"
    (tbl_proposal_model ~tables:"pr[patch] : probability = [0.5, 1.5]" ());
  (* Overflow after unit conversion *)
  compile_expect_error_code ~code:"E382" ~contains:"overflows"
    (tbl_proposal_model ~tables:"d[patch] : duration 'years = [1e308, 1.0]" ());
  (* Boundary values accepted: 0 for non-negative kinds, [0,1] for prob, negatives for real/instant *)
  ignore (compile_expect_ok
    (tbl_proposal_model ~tables:"\
      r[patch]  : rate 'per_day = [0.0, 0.5]\n\
      pr[patch] : probability   = [0.0, 1.0]\n\
      n[patch]  : count         = [0, 10]\n\
      w[patch]  : positive      = [0.0, 2.5]\n\
      d[patch]  : duration 'days = [0.0, 5.0]\n\
      z[patch]  : real          = [-10.0, 10.0]\n\
      ts[patch] : instant       = [-5.0, 5.0]" ()))

let test_tbl_e382_inline_negative_constants () =
  (* Negative inline constants must be refused with E382 for every non-negative kind *)
  compile_expect_error_code ~code:"E382" ~contains:"rate"
    (tbl_proposal_model ~tables:"r[patch] : rate 'per_day = [-0.1, 0.2]" ());
  compile_expect_error_code ~code:"E382" ~contains:"probability"
    (tbl_proposal_model ~tables:"pr[patch] : probability = [-0.01, 0.5]" ());
  compile_expect_error_code ~code:"E382" ~contains:"count"
    (tbl_proposal_model ~tables:"n[patch] : count = [-1, 10]" ());
  compile_expect_error_code ~code:"E382" ~contains:"positive"
    (tbl_proposal_model ~tables:"w[patch] : positive = [-0.5, 1.0]" ());
  compile_expect_error_code ~code:"E382" ~contains:"duration"
    (tbl_proposal_model ~tables:"d[patch] : duration 'days = [-1.0, 5.0]" ())

let test_tbl_e382_read_and_default_range_checks () =
  (* File value out of range for every constrained kind + non-finite *)
  with_temp_tsv ~prefix:"e382_rate" "patch\tr\na\t-0.1\nb\t0.2\n" (fun path ->
    compile_expect_error_code ~code:"E382" ~contains:"rate"
      (tbl_proposal_model ~tables:(Printf.sprintf {|r[patch] : rate 'per_day = read("%s")|} path) ()));
  with_temp_tsv ~prefix:"e382_prob_neg" "patch\tpr\na\t-0.1\nb\t0.5\n" (fun path ->
    compile_expect_error_code ~code:"E382" ~contains:"probability"
      (tbl_proposal_model ~tables:(Printf.sprintf {|pr[patch] : probability = read("%s")|} path) ()));
  with_temp_tsv ~prefix:"e382_prob_hi" "patch\tpr\na\t0.5\nb\t1.2\n" (fun path ->
    compile_expect_error_code ~code:"E382" ~contains:"probability"
      (tbl_proposal_model ~tables:(Printf.sprintf {|pr[patch] : probability = read("%s")|} path) ()));
  with_temp_tsv ~prefix:"e382_count" "patch\tn\na\t-1\nb\t10\n" (fun path ->
    compile_expect_error_code ~code:"E382" ~contains:"count"
      (tbl_proposal_model ~tables:(Printf.sprintf {|n[patch] : count = read("%s")|} path) ()));
  with_temp_tsv ~prefix:"e382_pos" "patch\tw\na\t-0.5\nb\t1.0\n" (fun path ->
    compile_expect_error_code ~code:"E382" ~contains:"positive"
      (tbl_proposal_model ~tables:(Printf.sprintf {|w[patch] : positive = read("%s")|} path) ()));
  with_temp_tsv ~prefix:"e382_dur" "patch\td\na\t-2.0\nb\t5.0\n" (fun path ->
    compile_expect_error_code ~code:"E382" ~contains:"duration"
      (tbl_proposal_model ~tables:(Printf.sprintf {|d[patch] : duration 'days = read("%s")|} path) ()));
  with_temp_tsv ~prefix:"e382_nan" "patch\tz\na\tNaN\nb\t1.0\n" (fun path ->
    compile_expect_error_code ~code:"E382" ~contains:"not finite"
      (tbl_proposal_model ~tables:(Printf.sprintf {|z[patch] : real = read("%s")|} path) ()));
  with_temp_tsv ~prefix:"e382_inf" "patch\tz\na\tinf\nb\t1.0\n" (fun path ->
    compile_expect_error_code ~code:"E382" ~contains:"not finite"
      (tbl_proposal_model ~tables:(Printf.sprintf {|z[patch] : real = read("%s")|} path) ()));
  with_temp_tsv ~prefix:"e382_ninf" "patch\tz\na\t-inf\nb\t1.0\n" (fun path ->
    compile_expect_error_code ~code:"E382" ~contains:"not finite"
      (tbl_proposal_model ~tables:(Printf.sprintf {|z[patch] : real = read("%s")|} path) ()));
  with_temp_tsv ~prefix:"e382_ovf" "patch\td\na\t1e308\nb\t1.0\n" (fun path ->
    compile_expect_error_code ~code:"E382" ~contains:"overflows"
      (tbl_proposal_model ~tables:(Printf.sprintf {|d[patch] : duration 'years = read("%s")|} path) ()));
  (* Out-of-range defaults on read() and external() *)
  with_temp_tsv ~prefix:"e382_def" "patch\tr\na\t0.1\n" (fun path ->
    compile_expect_error_code ~code:"E382" ~contains:"default"
      (tbl_proposal_model ~tables:(Printf.sprintf {|r[patch] : rate 'per_day = read("%s", default = -0.1)|} path) ()));
  compile_expect_error_code ~code:"E382" ~contains:"default"
    (tbl_proposal_model ~tables:{|pr[patch] : probability = external("p", default = 1.5)|} ());
  compile_expect_error_code ~code:"E382" ~contains:"default"
    (tbl_proposal_model ~tables:{|d[patch] : duration 'years = external("d", default = 1e308)|} ())

(* 5. E383 file header, column matching, and ignore = [...] *)

let test_tbl_e383_header_and_ignore_errors () =
  (* Blank header column *)
  with_temp_tsv ~prefix:"e383_blank" "patch\t\tpop\na\tx\t10\nb\ty\t20\n" (fun path ->
    compile_expect_error_code ~code:"E383" ~contains:"blank column name"
      (tbl_proposal_model ~tables:(Printf.sprintf {|pop[patch] : count = read("%s")|} path) ()));
  (* Duplicate header column *)
  with_temp_tsv ~prefix:"e383_dup" "patch\tmeta\tmeta\tpop\na\tx\ty\t10\nb\tx\ty\t20\n" (fun path ->
    compile_expect_error_code ~code:"E383" ~contains:"duplicate column header"
      (tbl_proposal_model ~tables:(Printf.sprintf {|pop[patch] : count = read("%s")|} path) ()));
  (* Missing axis column *)
  with_temp_tsv ~prefix:"e383_noaxis" "zone\tpop\na\t10\nb\t20\n" (fun path ->
    compile_expect_error_code ~code:"E383" ~contains:"expects axis column 'patch'"
      (tbl_proposal_model ~tables:(Printf.sprintf {|pop[patch] : count = read("%s")|} path) ()));
  (* Missing value column *)
  with_temp_tsv ~prefix:"e383_noval" "patch\tother\na\t10\nb\t20\n" (fun path ->
    compile_expect_error_code ~code:"E383" ~contains:"expects value column 'pop'"
      (tbl_proposal_model ~tables:(Printf.sprintf {|pop[patch] : count = read("%s")|} path) ()));
  (* Unread dimension-named column refused by default, accepted with ignore = ["year"] *)
  with_temp_tsv ~prefix:"e383_dimcol" "year\tsummer_start\ny1\t10\ny2\t20\n" (fun path ->
    compile_expect_error_code ~code:"E383" ~contains:"matches declared dimension 'year'"
      (tbl_proposal_model ~dims:"patch = [a, b]  year = [y1, y2]"
         ~tables:(Printf.sprintf {|summer_start : instant[] = read("%s")|} path) ());
    let m_ok = compile_expect_ok
      (tbl_proposal_model ~dims:"patch = [a, b]  year = [y1, y2]"
         ~tables:(Printf.sprintf {|summer_start : instant[] = read("%s", ignore = ["year"])|} path) ()) in
    let tbl = find_table_exn m_ok "summer_start" in
    (match tbl.Ir.values with
     | Ir.Lists { offsets = [0; 2]; values = [Ir.Const 10.0; Ir.Const 20.0] } -> ()
     | _ -> Alcotest.fail "expected 2-element list after ignore = [\"year\"]");
    (* External records ext_ignore and ext_declared_dims *)
    let m_ext = compile_expect_ok
      (tbl_proposal_model ~dims:"patch = [a, b]  year = [y1, y2]"
         ~tables:{|summer_start : instant[] = external("cal", ignore = ["year"])|} ()) in
    let ext_tbl = find_table_exn m_ext "summer_start" in
    (match ext_tbl.Ir.values with
     | Ir.External e ->
       Alcotest.(check (list string)) "ext_ignore" ["year"] e.ext_ignore;
       Alcotest.(check (list string)) "ext_declared_dims" ["patch"; "year"] e.ext_declared_dims
     | _ -> Alcotest.fail "expected External table");
    (* ignore naming column absent from file *)
    compile_expect_error_code ~code:"E383" ~contains:"no column 'ghost'"
      (tbl_proposal_model ~dims:"patch = [a, b]  year = [y1, y2]"
         ~tables:(Printf.sprintf {|summer_start : instant[] = read("%s", ignore = ["year", "ghost"])|} path) ());
    (* ignore naming value column *)
    compile_expect_error_code ~code:"E383" ~contains:"which is read by this table"
      (tbl_proposal_model ~dims:"patch = [a, b]  year = [y1, y2]"
         ~tables:(Printf.sprintf {|summer_start : instant[] = read("%s", ignore = ["summer_start"])|} path) ());
    (* duplicate entry in ignore *)
    compile_expect_error_code ~code:"E383" ~contains:"more than once"
      (tbl_proposal_model ~dims:"patch = [a, b]  year = [y1, y2]"
         ~tables:(Printf.sprintf {|summer_start : instant[] = read("%s", ignore = ["year", "year"])|} path) ());
    (* non-string / non-list ignore *)
    compile_expect_error_code ~code:"E383" ~contains:"quoted column name"
      (tbl_proposal_model ~dims:"patch = [a, b]  year = [y1, y2]"
         ~tables:(Printf.sprintf {|summer_start : instant[] = read("%s", ignore = [year])|} path) ());
    compile_expect_error_code ~code:"E383" ~contains:"list of quoted column names"
      (tbl_proposal_model ~dims:"patch = [a, b]  year = [y1, y2]"
         ~tables:(Printf.sprintf {|summer_start : instant[] = read("%s", ignore = "year")|} path) ()));
  (* ignore naming an axis column *)
  compile_expect_error_code ~code:"E383" ~contains:"which is read by this table"
    (tbl_proposal_model ~tables:{|pop[patch] : count = external("pop", ignore = ["patch"])|} ())

(* 6. E384 invalid default *)

let test_tbl_e384_invalid_default () =
  (* Non-constant default (parameter) *)
  compile_expect_error_code ~code:"E384" ~contains:"constant number"
    (tbl_proposal_model ~tables:{|w[patch] : positive = external("w", default = beta)|} ());
  (* date(...) default on non-instant table *)
  compile_expect_error_code ~code:"E384" ~contains:"only on an `instant` table"
    (tbl_proposal_model ~origin:{|origin = date("2020-01-01")|}
       ~tables:{|w[patch] : real = external("w", default = date("2020-01-15"))|} ());
  (* default = [] on scalar table *)
  compile_expect_error_code ~code:"E384" ~contains:"only on an indexed list table"
    (tbl_proposal_model ~tables:{|w[patch] : positive = external("w", default = [])|} ());
  (* default = [] on zero-axis list table *)
  compile_expect_error_code ~code:"E384" ~contains:"meaningless on a list with no axes"
    (tbl_proposal_model ~tables:{|dates : instant[] = external("d", default = [])|} ());
  (* Scalar default on indexed list table *)
  compile_expect_error_code ~code:"E384" ~contains:"cannot take a scalar `default`"
    (tbl_proposal_model ~tables:{|campaigns[patch] : instant[] = external("c", default = 0.0)|} ());
  (* Scalar default on zero-axis list table *)
  compile_expect_error_code ~code:"E384" ~contains:"cannot take a scalar `default`"
    (tbl_proposal_model ~tables:{|dates : instant[] = external("d", default = 0.0)|} ())

(* 7. E385 list misuse *)

let test_tbl_e385_list_misuse () =
  (* Indexed list in rate expression (both indexed and positional on unindexed list) *)
  compile_expect_error_code ~code:"E385" ~contains:"cannot be indexed as a scalar"
    (tbl_proposal_model
       ~tables:"campaigns[patch] : instant[] = [[10, 20], []]"
       ~rate:"beta * campaigns[p] * S[p]" ());
  compile_expect_error_code ~code:"E385" ~contains:"cannot be indexed as a scalar"
    (tbl_proposal_model
       ~tables:"dates : instant[] = [10, 20]"
       ~rate:"beta * dates[0] * S[p]" ());
  (* Bare list in rate expression *)
  compile_expect_error_code ~code:"E385" ~contains:"cannot be used as a scalar"
    (tbl_proposal_model
       ~tables:"dates : instant[] = [10, 20]"
       ~rate:"beta * dates * S[p]" ());
  (* Family binder over a list table *)
  compile_expect_error_code ~code:"E385" ~contains:"cannot bind"
    (tbl_proposal_model
       ~tables:"dates : instant[] = [10, 20]"
       ~events:"events { ev[i in dates] : add(I[a], 1) at [10] }" ());
  (* List table in `where` guard *)
  compile_expect_error_code ~code:"E385" ~contains:"where"
    (tbl_proposal_model
       ~tables:"campaigns[patch] : instant[] = [[10, 20], []]"
       ~rate:"beta * S[p] * sum(q in patch where campaigns[q] < 50, I[q])" ());
  (* List table in `table =` forcing *)
  compile_expect_error_code ~code:"E385" ~contains:"interpolated"
    (tbl_proposal_model
       ~tables:"campaigns[patch] : instant[] = [[10, 20], []]"
       ~forcing:"forcing { f : interpolated 'ratio { table = campaigns  time_dim = patch  method = linear } }" ());
  (* Non-instant list (`real[]`) passed to `at` (bare and inside brackets) *)
  compile_expect_error_code ~code:"E385" ~contains:"instant[]"
    (tbl_proposal_model
       ~tables:"xs : real[] = [1.0, 2.0]"
       ~events:"events { ev : add(I[a], 1) at xs }" ());
  compile_expect_error_code ~code:"E385" ~contains:"instant[]"
    (tbl_proposal_model
       ~tables:"xs : real[] = [1.0, 2.0]"
       ~events:"events { ev : add(I[a], 1) at [0, xs] }" ());
  (* Non-list passed to bare `at` *)
  compile_expect_error_code ~code:"E385" ~contains:"without brackets"
    (tbl_proposal_model
       ~tables:"st[patch] : instant = [10, 20]"
       ~events:"events { ev : add(I[a], 1) at st }" ())

(* 8. Named indexing in both orders on an asymmetric 2x2 matrix *)

let test_tbl_named_indexing_both_orders_asymmetric () =
  let compile_with_lookup tables lookup =
    let m = compile_expect_ok
      (tbl_proposal_model ~tables ~rate:("beta * " ^ lookup ^ " * S[p]") ()) in
    (find_transition m "inf_a").Ir.rate
  in
  let mob_tables = "mobility[src: patch, dst: patch] : positive = [[1.0, 2.0], [3.0, 4.0]]" in
  let r_ab_1 = compile_with_lookup mob_tables "mobility[src = a, dst = b]" in
  let r_ab_2 = compile_with_lookup mob_tables "mobility[dst = b, src = a]" in
  let r_ba_1 = compile_with_lookup mob_tables "mobility[src = b, dst = a]" in
  let r_ba_2 = compile_with_lookup mob_tables "mobility[dst = a, src = b]" in
  let r_pos_ab = compile_with_lookup mob_tables "mobility[a, b]" in
  Alcotest.(check bool) "mobility[src=a, dst=b] == mobility[dst=b, src=a]" true (r_ab_1 = r_ab_2);
  Alcotest.(check bool) "mobility[src=a, dst=b] == mobility[a, b]" true (r_ab_1 = r_pos_ab);
  Alcotest.(check bool) "mobility[src=b, dst=a] == mobility[dst=a, src=b]" true (r_ba_1 = r_ba_2);
  Alcotest.(check bool) "asymmetric: (a,b) != (b,a)" true (r_ab_1 <> r_ba_1);
  (* Also verify `from` and `to` keywords as axis labels + named indexing *)
  let ft_tables = "M[from: patch, to: patch] : positive = [[1.0, 2.0], [3.0, 4.0]]" in
  let f_ab_1 = compile_with_lookup ft_tables "M[from = a, to = b]" in
  let f_ab_2 = compile_with_lookup ft_tables "M[to = b, from = a]" in
  let f_ba   = compile_with_lookup ft_tables "M[from = b, to = a]" in
  Alcotest.(check bool) "M[from=a, to=b] == M[to=b, from=a]" true (f_ab_1 = f_ab_2);
  Alcotest.(check bool) "M asymmetric (a,b) != (b,a)" true (f_ab_1 <> f_ba)

(* 9. Inline jagged list tables + CSR offsets & Serde round-trip *)

let test_tbl_inline_jagged_lists_and_serde () =
  let m = compile_expect_ok
    (tbl_proposal_model
       ~tables:"\
         campaigns[patch] : instant[] = [[10, 20], []]\n\
         dates : instant[] = [10, 20, 30]" ()) in
  let check_model (mdl : Ir.model) =
    let camp = find_table_exn mdl "campaigns" in
    Alcotest.(check string) "campaigns kind" "instant" (Ir.param_kind_name camp.Ir.kind);
    Alcotest.(check int) "campaigns 1 axis" 1 (List.length camp.Ir.axes);
    let ax = List.hd camp.Ir.axes in
    Alcotest.(check string) "axis_label" "patch" ax.Ir.axis_label;
    Alcotest.(check string) "axis_dim" "patch" ax.Ir.axis_dim;
    Alcotest.(check (list string)) "axis_levels" ["a"; "b"] ax.Ir.axis_levels;
    (match camp.Ir.values with
     | Ir.Lists { offsets; values } ->
       Alcotest.(check (list int)) "campaigns CSR offsets" [0; 2; 2] offsets;
       let fs = List.map (function Ir.Const x -> x | _ -> Alcotest.fail "non-const") values in
       Alcotest.(check (list (float 1e-9))) "campaigns CSR values" [10.0; 20.0] fs
     | _ -> Alcotest.fail "expected Lists for campaigns");
    let dates = find_table_exn mdl "dates" in
    Alcotest.(check int) "dates 0 axes" 0 (List.length dates.Ir.axes);
    (match dates.Ir.values with
     | Ir.Lists { offsets; values } ->
       Alcotest.(check (list int)) "dates CSR offsets" [0; 3] offsets;
       let fs = List.map (function Ir.Const x -> x | _ -> Alcotest.fail "non-const") values in
       Alcotest.(check (list (float 1e-9))) "dates CSR values" [10.0; 20.0; 30.0] fs
     | _ -> Alcotest.fail "expected Lists for dates")
  in
  check_model m;
  let m2 = match Serde.model_of_string (Serde.model_to_string m) with
    | Ok m2 -> m2
    | Error e -> Alcotest.failf "serde round-trip failed: %s" e
  in
  check_model m2

(* 10. Valid default forms: [], signed numeric, and date(...) *)

let test_tbl_valid_defaults () =
  (* read() with default = [], default = -1.5, default = date("2020-01-15") *)
  with_temp_tsv ~prefix:"def_list" "patch\tcampaigns\na\t10\na\t20\n" (fun p_list ->
  with_temp_tsv ~prefix:"def_real" "patch\tshift\na\t1.0\n" (fun p_real ->
  with_temp_tsv ~prefix:"def_date" "patch\tstart\na\t2020-01-06\n" (fun p_date ->
    let m = compile_expect_ok
      (tbl_proposal_model
         ~origin:{|origin = date("2020-01-01")|}
         ~tables:(Printf.sprintf
           {|campaigns[patch] : instant[] = read("%s", default = [])
             shift[patch]     : real      = read("%s", default = -1.5)
             start[patch]     : instant   = read("%s", default = date("2020-01-15"))
             ext_camp[patch]  : instant[] = external("ec", default = [])
             ext_shift[patch] : real      = external("es", default = -1.5)
             ext_start[patch] : instant   = external("et", default = date("2020-01-15"))|}
           p_list p_real p_date) ()) in
    (* Verify read() defaults *)
    (match (find_table_exn m "campaigns").Ir.values with
     | Ir.Lists { offsets = [0; 2; 2]; values = [Ir.Const 10.0; Ir.Const 20.0] } -> ()
     | _ -> Alcotest.fail "read() default=[] should yield empty slice for missing level b");
    assert_inline_const ~epsilon:1e-9 (find_table_exn m "shift") 0 1.0;
    assert_inline_const ~epsilon:1e-9 (find_table_exn m "shift") 1 (-1.5);
    assert_inline_const ~epsilon:1e-9 (find_table_exn m "start") 0 5.0;
    assert_inline_const ~epsilon:1e-9 (find_table_exn m "start") 1 14.0;
    (* Verify external() defaults survive Serde round-trip *)
    let m2 = match Serde.model_of_string (Serde.model_to_string m) with
      | Ok m2 -> m2 | Error e -> Alcotest.failf "serde failed: %s" e in
    (match (find_table_exn m2 "ext_camp").Ir.values with
     | Ir.External { ext_cell = Ir.CellMany; ext_default = Some Ir.DefaultEmptyList; _ } -> ()
     | _ -> Alcotest.fail "ext_camp should have CellMany + DefaultEmptyList");
    (match (find_table_exn m2 "ext_shift").Ir.values with
     | Ir.External { ext_cell = Ir.CellOne; ext_default = Some (Ir.DefaultValue v); _ }
       when Float.abs (v -. (-1.5)) < 1e-9 -> ()
     | _ -> Alcotest.fail "ext_shift should have DefaultValue (-1.5)");
    (match (find_table_exn m2 "ext_start").Ir.values with
     | Ir.External { ext_cell = Ir.CellOne; ext_default = Some (Ir.DefaultValue v); ext_scale; _ }
       when Float.abs (v -. 14.0) < 1e-9 && Float.abs (ext_scale -. 1.0) < 1e-9 -> ()
     | _ -> Alcotest.fail "ext_start should have DefaultValue 14.0 with ext_scale = 1.0"))))

(* 11. Schedules: at LIST / at = LIST, date_range, mixed, indexed, scalar lookup, schedule_sources *)

let test_tbl_schedules_at_list_forms () =
  let m = compile_expect_ok
    (tbl_proposal_model
       ~origin:{|origin = date("2020-01-01")|}
       ~tables:"summer_start : instant[] = [10, 20, 30]"
       ~events:{|
         events {
           ev_tr  : transfer(fraction = 0.5, from = S[a], to = I[a]) at summer_start
           ev_add : add(I[a], 5) at summer_start
           ev_set : { at = summer_start  I[a] = 10 }
           ev_dr  : add(I[b], 1) at date_range(date("2020-01-01"), date("2020-01-15"), every = 7 'days)
           ev_mix : add(I[a], 2) at [0, summer_start]
         }
       |} ()) in
  let expect_at name expected =
    let iv = find_intervention_exn m name in
    Alcotest.(check (list string)) (name ^ " schedule_sources empty") [] iv.Ir.schedule_sources;
    match iv.Ir.fire with
    | Ir.Scheduled (Ir.AtTimes ts) ->
      Alcotest.(check (list (float 1e-9))) name expected ts
    | _ -> Alcotest.failf "%s: expected AtTimes" name
  in
  expect_at "ev_tr"  [10.0; 20.0; 30.0];
  expect_at "ev_add" [10.0; 20.0; 30.0];
  expect_at "ev_set" [10.0; 20.0; 30.0];
  expect_at "ev_dr"  [0.0; 7.0; 14.0];
  expect_at "ev_mix" [0.0; 10.0; 20.0; 30.0]

let test_tbl_schedules_indexed_and_scalar_and_external () =
  with_temp_tsv ~prefix:"sched_start" "patch\tr_start\na\t12\nb\t24\n" (fun p_start ->
  with_temp_tsv ~prefix:"sched_camp" "patch\tr_camp\na\t5\na\t15\n" (fun p_camp ->
    let m = compile_expect_ok
      (tbl_proposal_model
         ~tables:(Printf.sprintf
           {|r_start[patch]  : instant   = read("%s")
             r_camp[patch]   : instant[] = read("%s", default = [])
             e_cal           : instant[] = external("cal")
             e_camp[patch]   : instant[] = external("camp", default = [])
             e_start[patch]  : instant   = external("starts")|}
           p_start p_camp)
         ~events:{|
           events {
             ev_rcamp_pos[p in patch]   : add(I[p], 1) at r_camp[p]
             ev_rcamp_named[p in patch] : add(I[p], 1) at r_camp[patch = p]
             ev_rstart[p in patch]      : add(I[p], 1) at [r_start[p]]
             ev_ecal_mix                : add(I[a], 1) at [0, e_cal]
             ev_ecamp_pos[p in patch]   : add(I[p], 1) at e_camp[p]
             ev_ecamp_named[p in patch] : add(I[p], 1) at e_camp[patch = p]
             ev_estart[p in patch]      : add(I[p], 1) at [e_start[p], e_start[p]]
           }
         |} ()) in
    let expect_times name expected =
      let iv = find_intervention_exn m name in
      Alcotest.(check (list string)) (name ^ " sources") [] iv.Ir.schedule_sources;
      match iv.Ir.fire with
      | Ir.Scheduled (Ir.AtTimes ts) ->
        Alcotest.(check (list (float 1e-9))) name expected ts
      | _ -> Alcotest.failf "%s: expected AtTimes" name
    in
    (* Read/inline indexed list (positional & named) and scalar lookup fold to AtTimes *)
    expect_times "ev_rcamp_pos_a"   [5.0; 15.0];
    expect_times "ev_rcamp_pos_b"   [];
    expect_times "ev_rcamp_named_a" [5.0; 15.0];
    expect_times "ev_rcamp_named_b" [];
    expect_times "ev_rstart_a"      [12.0];
    expect_times "ev_rstart_b"      [24.0];
    (* External list & scalar schedules emit AtUnbound + schedule_sources, and survive Serde *)
    let m2 = match Serde.model_of_string (Serde.model_to_string m) with
      | Ok m2 -> m2 | Error e -> Alcotest.failf "serde round-trip failed: %s" e in
    let iv_mix = find_intervention_exn m2 "ev_ecal_mix" in
    Alcotest.(check (list string)) "ev_ecal_mix sources" ["cal"] iv_mix.Ir.schedule_sources;
    (match iv_mix.Ir.fire with
     | Ir.Scheduled (Ir.AtUnbound [Ir.SchedTime (Ir.Const 0.0); Ir.SchedList { table = "e_cal"; cell = 0 }]) -> ()
     | _ -> Alcotest.fail "ev_ecal_mix: expected AtUnbound [Const 0; SchedList e_cal 0]");
    let check_ecamp name expected_cell =
      let iv = find_intervention_exn m2 name in
      Alcotest.(check (list string)) (name ^ " sources") ["camp"] iv.Ir.schedule_sources;
      match iv.Ir.fire with
      | Ir.Scheduled (Ir.AtUnbound [Ir.SchedList { table = "e_camp"; cell }]) ->
        Alcotest.(check int) (name ^ " cell") expected_cell cell
      | _ -> Alcotest.failf "%s: expected AtUnbound [SchedList e_camp]" name
    in
    check_ecamp "ev_ecamp_pos_a" 0;
    check_ecamp "ev_ecamp_pos_b" 1;
    check_ecamp "ev_ecamp_named_a" 0;
    check_ecamp "ev_ecamp_named_b" 1;
    let iv_es = find_intervention_exn m2 "ev_estart_b" in
    Alcotest.(check (list string)) "ev_estart_b deduped sources" ["starts"] iv_es.Ir.schedule_sources;
    (match iv_es.Ir.fire with
     | Ir.Scheduled (Ir.AtUnbound [Ir.SchedTime (Ir.TableLookup ("e_start", [Ir.Const 1.0]));
                                   Ir.SchedTime (Ir.TableLookup ("e_start", [Ir.Const 1.0]))]) -> ()
     | _ -> Alcotest.fail "ev_estart_b: expected AtUnbound with TableLookup e_start[1]")))

(* 12. File format edge cases in read() *)

let test_tbl_read_bom_crlf_and_row_shape () =
  (* UTF-8 BOM + CRLF + comments + blank lines *)
  let bom_crlf = "\xef\xbb\xbf# comment\r\n\r\npatch\tpop\r\na\t100\r\n# mid comment\r\nb\t250\r\n" in
  with_temp_tsv ~prefix:"bom_crlf" bom_crlf (fun path ->
    let m = compile_expect_ok
      (tbl_proposal_model ~tables:(Printf.sprintf {|pop[patch] : count = read("%s")|} path) ()) in
    let tbl = find_table_exn m "pop" in
    assert_inline_const ~epsilon:1e-9 tbl 0 100.0;
    assert_inline_const ~epsilon:1e-9 tbl 1 250.0);
  (* Trailing blank TSV cell must NOT be stripped: triggers E209 blank value *)
  with_temp_tsv ~prefix:"blank_cell" "patch\tpop\na\t\nb\t20\n" (fun path ->
    compile_expect_error_code ~code:"E209" ~contains:"blank value"
      (tbl_proposal_model ~tables:(Printf.sprintf {|pop[patch] : count = read("%s")|} path) ()));
  (* Short row and long row trigger E206 *)
  with_temp_tsv ~prefix:"short_row" "patch\tpop\na\nb\t20\n" (fun path ->
    compile_expect_error_code ~code:"E206" ~contains:"expected 2"
      (tbl_proposal_model ~tables:(Printf.sprintf {|pop[patch] : count = read("%s")|} path) ()));
  with_temp_tsv ~prefix:"long_row" "patch\tpop\na\t10\textra\nb\t20\n" (fun path ->
    compile_expect_error_code ~code:"E206" ~contains:"expected 2"
      (tbl_proposal_model ~tables:(Printf.sprintf {|pop[patch] : count = read("%s")|} path) ()))

let test_tbl_read_iso_dates_and_duration_refusal () =
  (* Pre-origin date + leap year 2024-02-29 *)
  with_temp_tsv ~prefix:"iso_ok" "patch\tts\na\t2023-12-27\nb\t2024-02-29\n" (fun path ->
    let m = compile_expect_ok
      (tbl_proposal_model
         ~origin:{|origin = date("2024-01-01")|}
         ~tables:(Printf.sprintf {|ts[patch] : instant = read("%s")|} path) ()) in
    let tbl = find_table_exn m "ts" in
    assert_inline_const ~epsilon:1e-9 tbl 0 (-5.0);
    assert_inline_const ~epsilon:1e-9 tbl 1 59.0);
  (* Invalid leap date 2023-02-29 refused with E209 *)
  with_temp_tsv ~prefix:"iso_badleap" "patch\tts\na\t2023-02-29\nb\t2024-01-01\n" (fun path ->
    compile_expect_error_code ~code:"E209" ~contains:"2023-02-29"
      (tbl_proposal_model
         ~origin:{|origin = date("2024-01-01")|}
         ~tables:(Printf.sprintf {|ts[patch] : instant = read("%s")|} path) ()));
  (* ISO date refused on a duration table *)
  with_temp_tsv ~prefix:"iso_dur" "patch\tdur\na\t2024-01-15\nb\t10\n" (fun path ->
    compile_expect_error_code ~code:"E209" ~contains:"duration"
      (tbl_proposal_model
         ~origin:{|origin = date("2024-01-01")|}
         ~tables:(Printf.sprintf {|dur[patch] : duration 'days = read("%s")|} path) ()))

let test_tbl_read_row_order_scalar_vs_list () =
  (* Scalar row-order invariance *)
  with_temp_tsv ~prefix:"ord_ab" "patch\tpop\na\t100\nb\t200\n" (fun p_ab ->
  with_temp_tsv ~prefix:"ord_ba" "patch\tpop\nb\t200\na\t100\n" (fun p_ba ->
    let m_ab = compile_expect_ok
      (tbl_proposal_model ~tables:(Printf.sprintf {|pop[patch] : count = read("%s")|} p_ab) ()) in
    let m_ba = compile_expect_ok
      (tbl_proposal_model ~tables:(Printf.sprintf {|pop[patch] : count = read("%s")|} p_ba) ()) in
    Alcotest.(check bool) "scalar table invariant to file row order" true
      ((find_table_exn m_ab "pop").Ir.values = (find_table_exn m_ba "pop").Ir.values)));
  (* List row-order preservation (unindexed & indexed) + empty zero-axis list *)
  with_temp_tsv ~prefix:"ord_list" "dates\n30\n10\n20\n" (fun p_list ->
  with_temp_tsv ~prefix:"ord_idx_list" "patch\tcampaigns\na\t30\nb\t5\na\t10\nb\t2\n" (fun p_idx ->
  with_temp_tsv ~prefix:"empty_list" "empty_dates\n" (fun p_empty ->
    let m = compile_expect_ok
      (tbl_proposal_model
         ~tables:(Printf.sprintf
           {|dates            : instant[] = read("%s")
             campaigns[patch] : instant[] = read("%s")
             empty_dates      : instant[] = read("%s")|}
           p_list p_idx p_empty) ()) in
    (match (find_table_exn m "dates").Ir.values with
     | Ir.Lists { offsets = [0; 3]; values = [Ir.Const 30.0; Ir.Const 10.0; Ir.Const 20.0] } -> ()
     | _ -> Alcotest.fail "unindexed list must preserve file row order [30; 10; 20]");
    (match (find_table_exn m "campaigns").Ir.values with
     | Ir.Lists { offsets = [0; 2; 4];
                  values = [Ir.Const 30.0; Ir.Const 10.0; Ir.Const 5.0; Ir.Const 2.0] } -> ()
     | _ -> Alcotest.fail "indexed list must preserve per-level file row order");
    (match (find_table_exn m "empty_dates").Ir.values with
     | Ir.Lists { offsets = [0; 0]; values = [] } -> ()
     | _ -> Alcotest.fail "header-only zero-axis list must produce empty Lists"))))

let tables_lists_one_format_tests = [
  "E128 old table declaration forms and missing kind", test_tbl_e128_migration_forms;
  "E129 fixed-size table cells (real[6])",             test_tbl_e129_fixed_size_cells;
  "E380 kind/unit pairing rules",                      test_tbl_e380_kind_unit_mismatch;
  "E381 axis label rules",                             test_tbl_e381_axis_label_errors;
  "E382 inline upper bound, scaling overflow & limits", test_tbl_e382_inline_upper_overflow_and_boundaries;
  "E382 inline negative constants refused",            test_tbl_e382_inline_negative_constants;
  "E382 read() and default range/non-finite checks",   test_tbl_e382_read_and_default_range_checks;
  "E383 file header, missing/dim cols, ignore=[...]",  test_tbl_e383_header_and_ignore_errors;
  "E384 invalid default forms",                        test_tbl_e384_invalid_default;
  "E385 list misuse in expr/binder/where/forcing/at",  test_tbl_e385_list_misuse;
  "named indexing in both orders on asymmetric 2x2",   test_tbl_named_indexing_both_orders_asymmetric;
  "inline jagged list tables CSR + Serde round-trip",  test_tbl_inline_jagged_lists_and_serde;
  "valid defaults ([], signed numeric, date())",       test_tbl_valid_defaults;
  "schedules: at LIST / at = LIST / date_range / mix", test_tbl_schedules_at_list_forms;
  "schedules: indexed/scalar/external + sources",      test_tbl_schedules_indexed_and_scalar_and_external;
  "read() edge cases: UTF-8 BOM, CRLF, blank/row len", test_tbl_read_bom_crlf_and_row_shape;
  "read() edge cases: ISO dates, leap year, duration", test_tbl_read_iso_dates_and_duration_refusal;
  "read() row order: scalar invariant vs list order",  test_tbl_read_row_order_scalar_vs_list;
]

(* ── Shared environmental stochasticity (`noise {}`) ─────────────────────── *)

let test_shared_noise_scalar_and_grad () =
  let src = {|
    time_unit = 'days
    compartments { S, V, I, R }
    parameters {
      beta      : rate
      gamma     : rate
      ve        : probability
      sigma_env : positive dim T
    }
    noise {
      #' Shared transmission shock for unvaccinated and vaccinated susceptibles.
      transmission : gamma_white_noise(intensity = sigma_env)
    }
    let N = S + V + I + R
    transitions {
      inf_S : S --> I @ overdispersed(beta * S * I / N, noise = transmission)
      inf_V : V --> I @ overdispersed((1 - ve) * beta * V * I / N, noise = transmission)
      rec   : I --> R @ gamma * I
    }
    init { S = 500  V = 500  I = 5 }
    simulate { from = 0 'days  to = 30 'days  dt = 1 'days }
  |} in
  let m = compile_expect_ok src in
  Alcotest.(check int) "1 noise process" 1 (List.length m.noise_processes);
  (match List.hd m.noise_processes with
   | Ir.IndependentGamma nd ->
     Alcotest.(check string) "driver name" "transmission" nd.nd_name;
     Alcotest.(check bool) "sigma_sq_grad has sigma_env" true
       (List.mem_assoc "sigma_env" nd.nd_sigma_sq_grad)
   | Ir.JointGamma _ -> Alcotest.fail "expected IndependentGamma");
  let check_shared name =
    let tr = List.find (fun (t : Ir.transition) -> t.name = name) m.transitions in
    match tr.draw_method with
    | Ir.DrawSharedOverdispersed { driver = "transmission" } -> ()
    | _ -> Alcotest.failf "expected DrawSharedOverdispersed transmission on %s" name
  in
  check_shared "inf_S";
  check_shared "inf_V";
  match compile_with_diags src with
  | Error e -> Alcotest.failf "expected compile success, got: %s" e
  | Ok detail ->
    let docs = Expander.build_doc_index detail.Compiler.ctx in
    Alcotest.(check bool) "doc_index records noise doc" true
      (List.mem_assoc "transmission" docs.di_noise)

let test_shared_noise_indexed_multi_dim () =
  let src = {|
    time_unit = 'days
    dimensions {
      region = [north, south]
      group  = [child, adult]
    }
    compartments { S, I, R }
    stratify(by = region)
    stratify(by = group)
    parameters {
      beta  : rate
      gamma : rate
      sigma[region, group] : positive dim T
    }
    noise {
      env[r in region, g in group] : gamma_white_noise(intensity = sigma[r, g])
    }
    let N = S + I + R
    transitions {
      inf[r in region, g in group] : S[r, g] --> I[r, g]
        @ overdispersed(beta * S[r, g] * I / N, noise = env[r, g])
      rec[r in region, g in group] : I[r, g] --> R[r, g] @ gamma * I[r, g]
    }
    init { S[r in region, g in group] = 500  I[r in region, g in group] = 5 }
    simulate { from = 0 'days  to = 10 'days  dt = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let names = List.concat_map Ir.noise_process_outputs m.noise_processes in
  Alcotest.(check (list string)) "4 expanded multi-index drivers"
    [ "env_north_child"; "env_north_adult"; "env_south_child"; "env_south_adult" ]
    names

let test_shared_noise_branching_transition () =
  let src = {|
    time_unit = 'days
    compartments { S, Ia, Is, R }
    parameters {
      beta      : rate
      gamma     : rate
      p_symp    : probability
      sigma_env : positive dim T
    }
    noise {
      env : gamma_white_noise(intensity = sigma_env)
    }
    let N = S + Ia + Is + R
    transitions {
      inf : S --> { Is : p_symp, Ia : 1 - p_symp }
        @ overdispersed(beta * S * (Ia + Is) / N, noise = env)
      rec_a : Ia --> R @ gamma * Ia
      rec_s : Is --> R @ gamma * Is
    }
    init { S = 990  Ia = 5  Is = 5 }
    simulate { from = 0 'days  to = 10 'days  dt = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let infs = List.filter (fun (t : Ir.transition) ->
      String.length t.name >= 4 && String.sub t.name 0 4 = "inf_") m.transitions in
  Alcotest.(check int) "2 expanded branch transitions" 2 (List.length infs);
  List.iter (fun (t : Ir.transition) ->
      match t.draw_method with
      | Ir.DrawSharedOverdispersed { driver = "env" } -> ()
      | _ -> Alcotest.failf "branch transition %s missing shared driver" t.name)
    infs

let test_shared_noise_via_erlang_competing_exit_allowed () =
  let src = {|
    time_unit = 'days
    compartments { S, E, I, R, D }
    parameters {
      beta   : rate
      gamma  : rate
      mu     : rate
      sigma  : positive dim T
    }
    noise {
      mort_env : gamma_white_noise(intensity = sigma)
    }
    let N = S + E + I + R
    transitions {
      inf     : S --> E @ beta * S * I / N
      prog    : E --> I via erlang(stages = 3, mean = 6 'days)
      rec     : I --> R @ gamma * I
      e_death : E --> D @ overdispersed(mu * E, noise = mort_env)
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days  dt = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let deaths = List.filter (fun (t : Ir.transition) ->
      String.length t.name >= 8 && String.sub t.name 0 8 = "e_death_") m.transitions in
  Alcotest.(check int) "3 stage copies of competing exit" 3 (List.length deaths);
  List.iter (fun (t : Ir.transition) ->
      match t.draw_method with
      | Ir.DrawSharedOverdispersed { driver = "mort_env" } -> ()
      | _ -> Alcotest.failf "stage copy %s missing shared driver" t.name)
    deaths

let test_shared_noise_via_erlang_compartments_binder_allowed () =
  let src = {|
    time_unit = 'days
    compartments { S, E, I, R }
    parameters {
      beta   : rate
      gamma  : rate
      mu     : rate
      sigma  : positive dim T
    }
    noise {
      mort_env : gamma_white_noise(intensity = sigma)
    }
    let N = S + E + I + R
    transitions {
      inf   : S --> E @ beta * S * I / N
      prog  : E --> I via erlang(stages = 3, mean = 6 'days)
      rec   : I --> R @ gamma * I
      death[c in compartments] : c --> @ overdispersed(mu * c, noise = mort_env)
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days  dt = 1 'days }
  |} in
  let m = compile_expect_ok src in
  let e_deaths = List.filter (fun (t : Ir.transition) ->
      String.length t.name >= 8 && String.sub t.name 0 8 = "death_E_") m.transitions in
  Alcotest.(check int) "3 stage copies via compartments binder" 3 (List.length e_deaths);
  List.iter (fun (t : Ir.transition) ->
      match t.draw_method with
      | Ir.DrawSharedOverdispersed { driver = "mort_env" } -> ()
      | _ -> Alcotest.failf "binder stage copy %s missing shared driver" t.name)
    e_deaths

let test_unshared_overdispersed_via_erlang_still_e361 () =
  let src = {|
    time_unit = 'days
    compartments { S, E, I, R, D }
    parameters {
      beta   : rate
      gamma  : rate
      mu     : rate
      sigma  : positive dim T
    }
    let N = S + E + I + R
    transitions {
      inf     : S --> E @ beta * S * I / N
      prog    : E --> I via erlang(stages = 3, mean = 6 'days)
      rec     : I --> R @ gamma * I
      e_death : E --> D @ overdispersed(mu * E, sigma)
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days  dt = 1 'days }
  |} in
  compile_expect_error_code ~code:"E361" ~contains:"noise {}" src

let test_shared_noise_e386_unknown_constructor () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  sigma : positive dim T }
    noise {
      env : brownian(intensity = sigma)
    }
    transitions {
      inf : S --> I @ overdispersed(beta * S * I / (S + I + R), noise = env)
      rec : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E386" ~contains:"gamma_white_noise" src

let test_shared_noise_e387_bad_args_and_binder () =
  let base noise_body = Printf.sprintf {|
    time_unit = 'days
    dimensions { age = [child, adult] }
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  sigma : positive dim T }
    noise { %s }
    transitions {
      inf : S --> I @ beta * S * I / (S + I + R)
      rec : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} noise_body in
  compile_expect_error_code ~code:"E387" ~contains:"intensity"
    (base "env : gamma_white_noise(sigma)");
  compile_expect_error_code ~code:"E387" ~contains:"intensity"
    (base "env : gamma_white_noise()");
  compile_expect_error_code ~code:"E387" ~contains:"intensity"
    (base "env : gamma_white_noise(scale = sigma)");
  compile_expect_error_code ~code:"E387" ~contains:"dimension"
    (base "env[c in compartments] : gamma_white_noise(intensity = sigma)")

let test_shared_noise_e388_unknown_driver () =
  let base rhs = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  sigma : positive dim T }
    noise { env : gamma_white_noise(intensity = sigma) }
    transitions {
      inf : S --> I @ overdispersed(beta * S * I / (S + I + R), noise = %s)
      rec : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} rhs in
  compile_expect_error_code ~code:"E388" ~contains:"missing" (base "missing");
  compile_expect_error_code ~code:"E388" ~contains:"sigma" (base "sigma");
  compile_expect_error_code ~code:"E388" ~contains:"noise driver" (base "0.1")

let test_shared_noise_e389_driver_outside_noise_arg () =
  let base extra tr = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  sigma : positive dim T }
    noise { env : gamma_white_noise(intensity = sigma) }
    %s
    transitions {
      inf : S --> I @ %s
      rec : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} extra tr in
  compile_expect_error_code ~code:"E389" ~contains:"noise = env"
    (base "" "overdispersed(beta * S * I / (S + I + R), env)");
  compile_expect_error_code ~code:"E389" ~contains:"noise"
    (base "" "beta * env * S * I / (S + I + R)");
  compile_expect_error_code ~code:"E389" ~contains:"noise"
    (base "let x = env" "beta * x * S * I / (S + I + R)")

let test_shared_noise_e390_state_dependent_intensity () =
  let base extra intensity = Printf.sprintf {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  sigma : positive dim T }
    %s
    noise { env : gamma_white_noise(intensity = %s) }
    transitions {
      inf : S --> I @ overdispersed(beta * S * I / (S + I + R), noise = env)
      rec : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} extra intensity in
  compile_expect_error_code ~code:"E390" ~contains:"S" (base "" "sigma * S / 1000");
  compile_expect_error_code ~code:"E390" ~contains:"compartment 'S'"
    (base "let N = S + I + R" "sigma * N / 1000")

let test_shared_noise_e278_name_collision () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  env : positive dim T }
    noise { env : gamma_white_noise(intensity = env) }
    transitions {
      inf : S --> I @ beta * S * I / (S + I + R)
      rec : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E278" ~contains:"env" src

let test_shared_noise_e308_dimension_even_when_unused () =
  (* `beta` has dimension 1/T, not T. Even though `unused_env` is never
     referenced by any transition, dimcheck must run before pruning and
     reject it with E308. *)
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate }
    noise { unused_env : gamma_white_noise(intensity = beta) }
    transitions {
      inf : S --> I @ beta * S * I / (S + I + R)
      rec : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  Fun.protect ~finally:(fun () -> Compiler.no_dim_check := true) (fun () ->
    Compiler.no_dim_check := false;
    compile_expect_error_code ~code:"E308" ~contains:"unused_env" src)

let test_shared_noise_w204_unused_pruned () =
  let src = {|
    time_unit = 'days
    dimensions { group = [child, adult] }
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  sigma[group] : positive dim T }
    noise { env[g in group] : gamma_white_noise(intensity = sigma[g]) }
    transitions {
      inf : S --> I @ overdispersed(beta * S * I / (S + I + R), noise = env[child])
      rec : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let (_, diags, _) = Compiler.collect_detail ~name:"t" src in
  let has_w204 = List.exists (fun (d : Diagnostics.diagnostic) ->
      d.code = "W204" && d.severity = Diagnostics.Warning) diags.Diagnostics.diags in
  Alcotest.(check bool) "W204 warning emitted for env_adult" true has_w204;
  let m = compile_expect_ok src in
  let names = List.concat_map Ir.noise_process_outputs m.noise_processes in
  Alcotest.(check (list string)) "unused adult driver pruned" [ "env_child" ] names

let test_shared_noise_e260_bad_overdispersed () =
  let src = {|
    time_unit = 'days
    compartments { S, I, R }
    parameters { beta : rate  gamma : rate  sigma : positive dim T }
    noise { env : gamma_white_noise(intensity = sigma) }
    transitions {
      inf : S --> I @ overdispersed(beta * S * I / (S + I + R), driver = env)
      rec : I --> R @ gamma * I
    }
    init { S = 990  I = 10 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E260" ~contains:"overdispersed" src

let shared_noise_tests = [
  "scalar noise driver, grad, and doc index", test_shared_noise_scalar_and_grad;
  "multi-index noise family expansion", test_shared_noise_indexed_multi_dim;
  "branching transition shares noise driver", test_shared_noise_branching_transition;
  "via erlang competing exit allows shared noise", test_shared_noise_via_erlang_competing_exit_allowed;
  "via erlang compartments binder allows shared noise", test_shared_noise_via_erlang_compartments_binder_allowed;
  "via erlang independent overdispersed still E361 with noise hint", test_unshared_overdispersed_via_erlang_still_e361;
  "E386 unknown noise process constructor", test_shared_noise_e386_unknown_constructor;
  "E387 invalid gamma_white_noise args and binder", test_shared_noise_e387_bad_args_and_binder;
  "E388 unknown or non-driver in noise =", test_shared_noise_e388_unknown_driver;
  "E389 driver used outside noise = arg", test_shared_noise_e389_driver_outside_noise_arg;
  "E390 state-dependent intensity direct and via let", test_shared_noise_e390_state_dependent_intensity;
  "E278 name collision with parameter", test_shared_noise_e278_name_collision;
  "E308 wrong intensity dim checked before pruning unused driver", test_shared_noise_e308_dimension_even_when_unused;
  "W204 unused driver warns and is pruned from IR", test_shared_noise_w204_unused_pruned;
  "E260 malformed overdispersed keyword argument", test_shared_noise_e260_bad_overdispersed;
]

(* ── Correlated environmental noise (JointGamma, proposal 2026-12-02) ──── *)

let test_correlated_noise_london_3age_and_roundtrip () =
  let src = {|
    time_unit = 'days
    dimensions {
      age   = [pre, school, adult]
      shock = [common, children, pre_only, school_only, adult_only]
    }
    compartments { S, I, R }
    stratify(by = age)
    parameters {
      beta : rate  gamma : rate  q : positive dim T
      u : probability  r : probability
    }
    let v = (1 - u) * r
    let private_child = (1 - u) * (1 - r)
    let private_adult = 1 - u
    tables {
      W[a: age, s: shock] : probability = [
        [u, v, private_child,             0,             0],
        [u, v,             0, private_child,             0],
        [u, 0,             0,             0, private_adult]
      ]
    }
    noise {
      env[age] : gamma_white_noise(intensity = q, fractions = W)
    }
    let N = S + I + R
    transitions {
      inf[a in age] : S[a] --> I[a]
        @ overdispersed(beta * S[a] * I / N, noise = env[a])
      rec[a in age] : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 500  I[a in age] = 5 }
    simulate { from = 0 'days  to = 10 'days  dt = 1 'days }
  |} in
  let m = compile_expect_ok src in
  Alcotest.(check int) "1 joint noise process" 1 (List.length m.noise_processes);
  (match List.hd m.noise_processes with
   | Ir.JointGamma jg ->
     Alcotest.(check string) "name" "env" jg.jg_name;
     Alcotest.(check (list string)) "outputs"
       [ "env_pre"; "env_school"; "env_adult" ] jg.jg_outputs;
     Alcotest.(check (option string)) "source_table" (Some "W") jg.jg_source_table;
     (match jg.jg_output_axes with
      | [ ax ] ->
        Alcotest.(check string) "output axis label" "a" ax.na_label;
        Alcotest.(check string) "output axis dim" "age" ax.na_dim
      | _ -> Alcotest.fail "expected 1 output axis");
     (match jg.jg_component_axis with
      | Some ax ->
        Alcotest.(check string) "comp axis label" "s" ax.na_label;
        Alcotest.(check string) "comp axis dim" "shock" ax.na_dim
      | None -> Alcotest.fail "expected component_axis");
     (match jg.jg_allocation with
      | Ir.AllocComponents cs ->
        Alcotest.(check int) "5 components" 5 (List.length cs);
        let c0 = List.nth cs 0 and c1 = List.nth cs 1 in
        Alcotest.(check string) "c0 name" "common" c0.gc_name;
        Alcotest.(check (list int)) "c0 consumers" [0; 1; 2] c0.gc_consumers;
        Alcotest.(check string) "c1 name" "children" c1.gc_name;
        Alcotest.(check (list int)) "c1 consumers" [0; 1] c1.gc_consumers
      | Ir.AllocExternalTable _ -> Alcotest.fail "expected AllocComponents")
   | Ir.IndependentGamma _ -> Alcotest.fail "expected JointGamma");
  (* JSON round-trip check *)
  let j = Serde.model_to_json m in
  let m2 = Serde.model_of_json j in
  Alcotest.(check bool) "IR JSON round-trip matches" true (m = m2)

let test_correlated_noise_multi_axis_and_external () =
  let src = {|
    time_unit = 'days
    dimensions {
      age   = [child, adult]
      patch = [north, south]
      shock = [s1, s2, s3]
    }
    compartments { S, I, R }
    stratify(by = age)
    stratify(by = patch)
    parameters { beta : rate  gamma : rate  q : positive dim T }
    tables {
      W[age, patch, shock] : probability = external("noise_alloc")
    }
    noise {
      env[age, patch] : gamma_white_noise(intensity = q, fractions = W)
    }
    let N = S + I + R
    transitions {
      inf[a in age, p in patch] : S[a, p] --> I[a, p]
        @ overdispersed(beta * S[a, p] * I / N, noise = env[a, p])
      rec[a in age, p in patch] : I[a, p] --> R[a, p] @ gamma * I[a, p]
    }
    init { S[a in age, p in patch] = 500  I[a in age, p in patch] = 5 }
    simulate { from = 0 'days  to = 10 'days  dt = 1 'days }
  |} in
  let m = compile_expect_ok src in
  match m.noise_processes with
  | [ Ir.JointGamma jg ] ->
    Alcotest.(check (list string)) "4 row-major outputs"
      [ "env_child_north"; "env_child_south"; "env_adult_north"; "env_adult_south" ]
      jg.jg_outputs;
    (match jg.jg_allocation with
     | Ir.AllocExternalTable "W" -> ()
     | _ -> Alcotest.fail "expected AllocExternalTable W")
  | _ -> Alcotest.fail "expected 1 JointGamma"

let test_correlated_noise_e391_indexing_mismatches () =
  let base noise_line = Printf.sprintf {|
    time_unit = 'days
    dimensions { age = [a1, a2]  patch = [p1, p2]  shock = [s1, s2] }
    compartments { S, I, R }
    stratify(by = age)
    parameters { beta : rate  gamma : rate  q : positive dim T }
    tables { W[age, shock] : probability = [[1, 0], [0, 1]] }
    noise { %s }
    transitions {
      inf[a in age] : S[a] --> I[a] @ overdispersed(beta * S[a] * I / (S + I + R), noise = env[a])
      rec[a in age] : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 500  I[a in age] = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} noise_line in
  (* binder + fractions -> E391 *)
  compile_expect_error_code ~code:"E391" ~contains:"fractions"
    (base "env[a in age] : gamma_white_noise(intensity = q, fractions = W)");
  (* bare axis without fractions -> E391 *)
  compile_expect_error_code ~code:"E391" ~contains:"fractions = W"
    (base "env[age] : gamma_white_noise(intensity = q)");
  (* mixed binder + bare axis -> E391 *)
  compile_expect_error_code ~code:"E391" ~contains:"mixes"
    (base "env[p in patch, age] : gamma_white_noise(intensity = q, fractions = W)")

let test_correlated_noise_e392_e393_table_shape_and_nominal_axes () =
  (* Wrong cell kind (positive instead of probability) -> E392 *)
  let bad_kind = {|
    time_unit = 'days
    dimensions { age = [a1, a2]  shock = [s1, s2] }
    compartments { S, I, R }
    stratify(by = age)
    parameters { beta : rate  gamma : rate  q : positive dim T }
    tables { W[age, shock] : positive = [[1, 0], [0, 1]] }
    noise { env[age] : gamma_white_noise(intensity = q, fractions = W) }
    transitions {
      inf[a in age] : S[a] --> I[a] @ overdispersed(beta * S[a] * I / (S + I + R), noise = env[a])
      rec[a in age] : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 500  I[a in age] = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E392" ~contains:"probability" bad_kind;
  (* Same-length different nominal dimension -> E393 *)
  let bad_nominal = {|
    time_unit = 'days
    dimensions { age = [a1, a2]  other = [o1, o2]  shock = [s1, s2] }
    compartments { S, I, R }
    stratify(by = age)
    parameters { beta : rate  gamma : rate  q : positive dim T }
    tables { W[other, shock] : probability = [[1, 0], [0, 1]] }
    noise { env[age] : gamma_white_noise(intensity = q, fractions = W) }
    transitions {
      inf[a in age] : S[a] --> I[a] @ overdispersed(beta * S[a] * I / (S + I + R), noise = env[a])
      rec[a in age] : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 500  I[a in age] = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E393" ~contains:"nominal dimension" bad_nominal

let test_correlated_noise_e394_disallowed_deps_and_nonscalar_intensity () =
  (* Time-dependent joint intensity -> E394 *)
  let time_dep = {|
    time_unit = 'days
    dimensions { age = [a1, a2]  shock = [s1, s2] }
    compartments { S, I, R }
    stratify(by = age)
    parameters { beta : rate  gamma : rate  q : positive dim T }
    forcing { f : sinusoidal 'ratio { amplitude = 0.2  period = 10 'days  phase = 0 'days  baseline = 1.0 } }
    tables { W[age, shock] : probability = [[1, 0], [0, 1]] }
    noise { env[age] : gamma_white_noise(intensity = q * f, fractions = W) }
    transitions {
      inf[a in age] : S[a] --> I[a] @ overdispersed(beta * S[a] * I / (S + I + R), noise = env[a])
      rec[a in age] : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 500  I[a in age] = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E394" ~contains:"forcing" time_dep;
  (* Non-scalar indexed parameter as joint intensity -> E394 *)
  let non_scalar = {|
    time_unit = 'days
    dimensions { age = [a1, a2]  shock = [s1, s2] }
    compartments { S, I, R }
    stratify(by = age)
    parameters { beta : rate  gamma : rate  q[age] : positive dim T }
    tables { W[age, shock] : probability = [[1, 0], [0, 1]] }
    noise { env[age] : gamma_white_noise(intensity = q, fractions = W) }
    transitions {
      inf[a in age] : S[a] --> I[a] @ overdispersed(beta * S[a] * I / (S + I + R), noise = env[a])
      rec[a in age] : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 500  I[a in age] = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E394" ~contains:"scalar" non_scalar

let test_correlated_noise_e395_column_uniformity_and_e396_row_sum () =
  (* Non-uniform shock column -> E395 *)
  let bad_col = {|
    time_unit = 'days
    dimensions { age = [a1, a2]  shock = [s1, s2, s3] }
    compartments { S, I, R }
    stratify(by = age)
    parameters { beta : rate  gamma : rate  q : positive dim T }
    tables { W[age, shock] : probability = [[0.3, 0.7, 0], [0.4, 0, 0.6]] }
    noise { env[age] : gamma_white_noise(intensity = q, fractions = W) }
    transitions {
      inf[a in age] : S[a] --> I[a] @ overdispersed(beta * S[a] * I / (S + I + R), noise = env[a])
      rec[a in age] : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 500  I[a in age] = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E395" ~contains:"shock column" bad_col;
  (* Constant row sum != 1 -> E396 *)
  let bad_row = {|
    time_unit = 'days
    dimensions { age = [a1, a2]  shock = [s1, s2] }
    compartments { S, I, R }
    stratify(by = age)
    parameters { beta : rate  gamma : rate  q : positive dim T }
    tables { W[age, shock] : probability = [[0.5, 0.3], [0, 1]] }
    noise { env[age] : gamma_white_noise(intensity = q, fractions = W) }
    transitions {
      inf[a in age] : S[a] --> I[a] @ overdispersed(beta * S[a] * I / (S + I + R), noise = env[a])
      rec[a in age] : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 500  I[a in age] = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  compile_expect_error_code ~code:"E396" ~contains:"sums to" bad_row

let test_correlated_noise_w204_partial_and_full_unused () =
  (* Partially used: retains full JointGamma while warning on unused output *)
  let partial = {|
    time_unit = 'days
    dimensions { age = [a1, a2]  shock = [s1, s2] }
    compartments { S, I, R }
    stratify(by = age)
    parameters { beta : rate  gamma : rate  q : positive dim T }
    tables { W[age, shock] : probability = [[1, 0], [0, 1]] }
    noise { env[age] : gamma_white_noise(intensity = q, fractions = W) }
    transitions {
      inf_a1 : S[a1] --> I[a1] @ overdispersed(beta * S[a1] * I / (S + I + R), noise = env[a1])
      rec[a in age] : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 500  I[a in age] = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let (_, diags, _) = Compiler.collect_detail ~name:"t" partial in
  let has_w204 = List.exists (fun (d : Diagnostics.diagnostic) ->
      d.code = "W204" && d.severity = Diagnostics.Warning) diags.Diagnostics.diags in
  Alcotest.(check bool) "W204 on unused output env_a2" true has_w204;
  let m = compile_expect_ok partial in
  Alcotest.(check int) "partially used JointGamma retained" 1 (List.length m.noise_processes);
  (* Fully unused: compile-time checks run, W204 emitted, process pruned *)
  let unused = {|
    time_unit = 'days
    dimensions { age = [a1, a2]  shock = [s1, s2] }
    compartments { S, I, R }
    stratify(by = age)
    parameters { beta : rate  gamma : rate  q : positive dim T }
    tables { W[age, shock] : probability = [[1, 0], [0, 1]] }
    noise { env[age] : gamma_white_noise(intensity = q, fractions = W) }
    transitions {
      inf[a in age] : S[a] --> I[a] @ beta * S[a] * I / (S + I + R)
      rec[a in age] : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 500  I[a in age] = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  let m_unused = compile_expect_ok unused in
  Alcotest.(check int) "fully unused JointGamma pruned" 0 (List.length m_unused.noise_processes)

let test_correlated_noise_inspect_symbolic_and_numeric () =
  let src = {|
    time_unit = 'days
    dimensions {
      age   = [pre, school, adult]
      shock = [common, children, pre_only, school_only, adult_only]
    }
    compartments { S, I, R }
    stratify(by = age)
    parameters { beta : rate  gamma : rate  q : positive dim T  u : probability  r : probability }
    let v = (1 - u) * r
    let private_child = (1 - u) * (1 - r)
    let private_adult = 1 - u
    tables {
      W[a: age, s: shock] : probability = [
        [u, v, private_child,             0,             0],
        [u, v,             0, private_child,             0],
        [u, 0,             0,             0, private_adult]
      ]
    }
    noise { env[age] : gamma_white_noise(intensity = q, fractions = W) }
    transitions {
      inf[a in age] : S[a] --> I[a] @ overdispersed(beta * S[a] * I / (S + I + R), noise = env[a])
      rec[a in age] : I[a] --> R[a] @ gamma * I[a]
    }
    init { S[a in age] = 500  I[a in age] = 5 }
    simulate { from = 0 'days  to = 10 'days }
  |} in
  match Compiler.compile_detail_result ~name:"t" ~filename:"t.camdl" src with
  | Error e -> Alcotest.failf "compile failed: %s" e
  | Ok { model; ctx; _ } ->
    let out = Fmt.str "%a" (fun ppf () -> Inspect.run_noise ppf model ctx None ~ascii:true) () in
    Alcotest.(check bool) "mentions output axis a: age" true
      (String.length out > 0 && contains_substring ~needle:"a: age" out);
    Alcotest.(check bool) "mentions component axis s: shock" true
      (contains_substring ~needle:"s: shock" out);
    Alcotest.(check bool) "mentions implied correlation matrix" true
      (contains_substring ~needle:"Implied correlation matrix (symbolic" out)

let correlated_noise_tests = [
  "London 3-age JointGamma compiles and JSON round-trips", test_correlated_noise_london_3age_and_roundtrip;
  "multi-axis JointGamma with external allocation table", test_correlated_noise_multi_axis_and_external;
  "E391 indexing vs fractions mismatches and mixed binders", test_correlated_noise_e391_indexing_mismatches;
  "E392 wrong kind and E393 nominal axis mismatch", test_correlated_noise_e392_e393_table_shape_and_nominal_axes;
  "E394 disallowed dependencies and non-scalar intensity", test_correlated_noise_e394_disallowed_deps_and_nonscalar_intensity;
  "E395 column uniformity and E396 constant row sum", test_correlated_noise_e395_column_uniformity_and_e396_row_sum;
  "W204 partial vs full unused JointGamma semantics", test_correlated_noise_w204_partial_and_full_unused;
  "camdlc inspect --noise symbolic output", test_correlated_noise_inspect_symbolic_and_numeric;
]

let () =
  Alcotest.run "compiler" [
    "tables_lists_one_format",
      List.map (fun (name, f) -> Alcotest.test_case name `Quick f) tables_lists_one_format_tests;
    "shared_noise",
      List.map (fun (name, f) -> Alcotest.test_case name `Quick f) shared_noise_tests;
    "correlated_noise",
      List.map (fun (name, f) -> Alcotest.test_case name `Quick f) correlated_noise_tests;
    "gh1211_let_cycle_under_origin",
      List.map (fun (name, f) -> Alcotest.test_case name `Quick f) gh1211_tests;
    "gh1202_simulate_requires_to",
      List.map (fun (name, f) -> Alcotest.test_case name `Quick f) gh1202_tests;
    "gh1201_singleton_declarations",
      List.map (fun (name, f) -> Alcotest.test_case name `Quick f) gh1201_tests;
    "gh1200_constant_at_times",
      List.map (fun (name, f) -> Alcotest.test_case name `Quick f) gh1200_tests;
    "gh1243_instant_units",
      List.map (fun (name, f) -> Alcotest.test_case name `Quick f) gh1243_tests;
    "time_positions_stage_1a",
      List.map (fun (name, f) -> Alcotest.test_case name `Quick f) stage_1a_tests;
    "time_positions_stage_1b",
      List.map (fun (name, f) -> Alcotest.test_case name `Quick f) stage_1b_tests;
    "unused_reduction_binder_a5", [
      Alcotest.test_case "E334 rejects a binder the reduction never uses"
        `Quick test_a5_unused_binder_rejected;
      Alcotest.test_case "the message names the silent multiplication"
        `Quick test_a5_message_says_the_reduction_multiplies;
      Alcotest.test_case "§4.4's `sum(b in age, I)` is rejected"
        `Quick test_a5_section_4_4_case_rejected;
      Alcotest.test_case "a binder used only by the `where` guard is legal"
        `Quick test_a5_guard_only_use_is_legal;
      Alcotest.test_case "nested sums with both binders used still compile"
        `Quick test_a5_nested_binders_both_used;
      Alcotest.test_case "E283 regression: a shadowing binder is not rerouted"
        `Quick test_a5_shadowed_binder_still_e283;
    ];
    "bare_indexed_let_a6", [
      Alcotest.test_case "E299 names the `let`, not a mangled identifier"
        `Quick test_a6_bare_indexed_let_names_the_let;
      Alcotest.test_case "E299 says the reference supplied no indices"
        `Quick test_a6_bare_indexed_let_says_it_needs_an_index;
      Alcotest.test_case "the diagnostic lands on the use site"
        `Quick test_a6_diagnostic_is_at_the_use_site;
      Alcotest.test_case "a bare shaped `let` is rejected too"
        `Quick test_a6_bare_shaped_let_rejected;
      Alcotest.test_case "a binder the body never mentions no longer compiles silently"
        `Quick test_a6_silently_dropped_binder_now_errors;
      Alcotest.test_case "indexed use and unindexed `let` still compile"
        `Quick test_a6_positive_controls;
    ];
    "empty_index_list_a4", [
      Alcotest.test_case "E204 rejects `I[]` on the compartment read path"
        `Quick test_a4_empty_index_on_compartment_rejected;
      Alcotest.test_case "E204's hint names the replacement forms"
        `Quick test_a4_hint_names_both_replacements;
      Alcotest.test_case "E204 fires on an unstratified compartment too"
        `Quick test_a4_empty_index_on_unstratified_compartment_rejected;
      Alcotest.test_case "sibling empty-index codes (E299/E202) are unchanged"
        `Quick test_a4_sibling_empty_index_codes_unchanged;
    ];
    "flat_multi_binder_sum_c2", [
      Alcotest.test_case "flat lowering is byte-identical to nested (incl. guards)"
        `Quick test_c2_flat_equals_nested;
      Alcotest.test_case "the identity check can fail (negative control)"
        `Quick test_c2_identity_check_is_not_vacuous;
      Alcotest.test_case "sum(family) equals the bare family name"
        `Quick test_c2_sum_of_family_equals_bare_name;
      Alcotest.test_case "E114 sum with binders but no body"
        `Quick test_c2_sum_without_body_is_named_error;
      Alcotest.test_case "E114 sum with the body before a binder"
        `Quick test_c2_sum_body_before_binder_is_named_error;
    ];
    "unknown_dimension_a1", [
      Alcotest.test_case "E263 names an undeclared dimension as undeclared"
        `Quick test_a1_undeclared_dim_named_as_undeclared;
      Alcotest.test_case "E263 keeps the level message for a real level typo"
        `Quick test_a1_mistyped_level_still_level_error;
    ];
    "undeclared_table_dim_gh490", [
      Alcotest.test_case "a never-indexed undeclared table axis is E263"
        `Quick test_gh490_unindexed_undeclared_table_dim_is_rejected;
      Alcotest.test_case "E263 is located at the table declaration"
        `Quick test_gh490_error_is_located_at_the_table_declaration;
      Alcotest.test_case "one undeclared axis, one E263"
        `Quick test_gh490_undeclared_table_dim_reports_once;
      Alcotest.test_case "declared table axes still compile (negative control)"
        `Quick test_gh490_declared_table_dims_still_compile;
      Alcotest.test_case "gh#491 undeclared time_dim errors at compile time"
        `Quick test_gh491_undeclared_time_dim_is_rejected_at_compile_time;
    ];
    "partial_index_hint_gh493", [
      Alcotest.test_case "both suggested forms compile"
        `Quick test_gh493_e287_hint_suggestions_compile;
      Alcotest.test_case "marginalize names a DROPPED axis, not the indexed one"
        `Quick test_gh493_marginalize_names_a_dropped_axis;
      Alcotest.test_case "no dimension names in level slots"
        `Quick test_gh493_hint_does_not_put_dim_names_in_level_slots;
      Alcotest.test_case "missing axes reuse the binders in scope"
        `Quick test_gh493_hint_reuses_enclosing_binders;
      Alcotest.test_case "no binder in scope falls back to a placeholder"
        `Quick test_gh493_hint_falls_back_to_placeholders;
    ];
    "empty_restricted_reduction_a3", [
      Alcotest.test_case "W202 aggregates one warning per source site"
        `Quick test_w202_empty_guard_warns;
      Alcotest.test_case "W202 is located at the `sum` binder"
        `Quick test_w202_empty_guard_has_loc;
      Alcotest.test_case "W202 silent when no guard is statically empty"
        `Quick test_w202_silent_when_every_domain_nonempty;
    ];
    "declaration_doc_comments", [
      Alcotest.test_case "documented model compiles"                  `Quick test_doc_comment_compiles;
      Alcotest.test_case "parameter docs reach the IR (@symbol/@ref)" `Quick test_doc_param_reaches_ir;
      Alcotest.test_case "dangling #' is a hard error (E001)"         `Quick test_doc_dangling_rejected;
      Alcotest.test_case "refused doc tag (@default) is E111"         `Quick test_doc_refused_tag;
      Alcotest.test_case "inspect --parameters shows doc prose + tags" `Quick test_doc_inspect_parameters;
      Alcotest.test_case "inspect --compartments shows doc prose"     `Quick test_doc_inspect_compartments;
      Alcotest.test_case "inspect --transitions shows doc prose"      `Quick test_doc_inspect_transition;
      Alcotest.test_case "inspect --summary shows dimension doc"      `Quick test_doc_inspect_dimension;
      Alcotest.test_case "non-parameter docs reach the dictionary"   `Quick test_doc_nonparam_reaches_ir;
      Alcotest.test_case "#' on a let compiles (gh#508)"             `Quick test_doc_on_let_compiles;
      Alcotest.test_case "inspect --let shows the let's doc prose"   `Quick test_doc_on_let_reaches_inspect;
      Alcotest.test_case "const let's doc reaches the parameter legend (gh#527)"
        `Quick test_const_let_doc_reaches_constant_legend;
    ];
    "model_doc_comments_gh750", [
      Alcotest.test_case "file-header #' block reaches docs.model"
        `Quick test_model_doc_reaches_ir;
      Alcotest.test_case "structured tags and repeated tags preserve file order"
        `Quick test_model_doc_structured_tags_and_repeats;
      Alcotest.test_case "absent (not empty) when the file has no header block"
        `Quick test_model_doc_absent_when_undocumented;
      Alcotest.test_case "the hashed model body does not move"
        `Quick test_model_doc_is_ir_neutral;
      Alcotest.test_case "round-trips compile -> IR -> parse"
        `Quick test_model_doc_round_trips_through_json;
      Alcotest.test_case "inspect --summary shows it"
        `Quick test_model_doc_reaches_inspect;
      Alcotest.test_case "a #' block after a declaration is still E001"
        `Quick test_model_doc_only_in_the_header;
      Alcotest.test_case "an unknown @tag is still E111 on a declaration"
        `Quick test_model_doc_tags_are_free_text_only_at_model_level;
    ];
    "quadratic_coupling_warning", [
      Alcotest.test_case "W104 on per-(p,q) transition" `Quick test_w104_perpair_warns;
      Alcotest.test_case "no W104 on summed-rate form" `Quick test_w104_summed_no_warn;
    ];
    "w104_forcing_data_absolute_path", [
      Alcotest.test_case "W104 fires on an absolute forcing data path"
        `Quick test_w104_forcing_data_absolute_warns;
      Alcotest.test_case "no W104 on a relative forcing data path"
        `Quick test_w104_forcing_data_relative_no_warn;
    ];
    "restricted_sum_where", [
      Alcotest.test_case "where dist[p,q] < r prunes to in-radius neighbours (fold off)"
        `Quick test_where_radius_prunes;
      Alcotest.test_case "E282 fitted-parameter threshold rejected"
        `Quick test_where_fitted_threshold_rejected;
      Alcotest.test_case "empty survivor set → coupling sum is Const 0.0 (fold off)"
        `Quick test_where_empty_survivors_const_zero;
      Alcotest.test_case "mask form: where mask[p,q] != 0 prunes to mask-1 neighbours"
        `Quick test_where_mask_prunes;
      Alcotest.test_case "boundary: dist == 50 excluded by strict `< 50`"
        `Quick test_where_boundary_excludes_equal;
      Alcotest.test_case "fitted kernel: gradient flows through the where-Reduce to G/rho"
        `Quick test_where_fitted_kernel_gradient;
      Alcotest.test_case "E217: a parameter in a sum predicate (gh#239)"
        `Quick test_gh239_parameter_in_sum_predicate_is_e217;
      Alcotest.test_case "E217: a compartment in a sum predicate (gh#239)"
        `Quick test_gh239_compartment_in_sum_predicate_is_e217;
      Alcotest.test_case "E217: a parameter in a let's sum predicate (gh#239)"
        `Quick test_gh239_parameter_in_let_sum_predicate_is_e217;
      Alcotest.test_case "loop vars / binders / levels in a sum predicate stay clean (gh#239)"
        `Quick test_gh239_legal_sum_predicates_stay_clean;
    ];
    "recursive_let_gh492", [
      Alcotest.test_case "a self-recursive let terminates with E201"
        `Quick test_gh492_self_recursive_let_terminates_with_a_diagnostic;
      Alcotest.test_case "mutual recursion names the full cycle"
        `Quick test_gh492_mutual_recursion_names_the_full_cycle;
      Alcotest.test_case "the indexed inline path terminates too"
        `Quick test_gh492_indexed_self_recursive_let_terminates;
      Alcotest.test_case "a legitimate let chain still compiles"
        `Quick test_gh492_let_chain_still_compiles;
      Alcotest.test_case "a self-reference in index position is not a cycle"
        `Quick test_gh492_self_reference_in_index_position_is_not_a_cycle;
    ];
    "index_shadowing", [
      Alcotest.test_case "E281 sum var shadows transition index"
        `Quick test_sum_var_shadows_transition_index_rejected;
      Alcotest.test_case "E281 sum var shadows event index"
        `Quick test_event_sum_shadow_rejected;
      Alcotest.test_case "distinct sum var still compiles"
        `Quick test_sum_var_distinct_from_index_ok;
    ];
    "binder_shadows_global_gh495", [
      Alcotest.test_case "binder over a declared parameter is E283"
        `Quick test_gh495_binder_shadowing_a_parameter_is_e283;
      Alcotest.test_case "the level name is not reported as undeclared"
        `Quick test_gh495_level_name_is_not_reported_as_undeclared;
      Alcotest.test_case "E283 is located at the binder"
        `Quick test_gh495_e283_is_located_at_the_binder;
      Alcotest.test_case "binder over a declared compartment is E283"
        `Quick test_gh495_binder_shadowing_a_compartment_is_e283;
      Alcotest.test_case "binder over a declared let is E283"
        `Quick test_gh495_binder_shadowing_a_let_is_e283;
      Alcotest.test_case "a binder named after a level still compiles"
        `Quick test_gh495_binder_named_after_a_level_still_compiles;
    ];
    "table_lookup_arity", [
      Alcotest.test_case "E202 under-indexed C_age[a] (rank 2)" `Quick test_table_lookup_under_indexed_e202;
      Alcotest.test_case "E202 over-indexed C_age[a,b,a] (rank 2)" `Quick test_table_lookup_over_indexed_e202;
      Alcotest.test_case "correct-arity C_age[a,b] still compiles" `Quick test_table_lookup_correct_arity_ok;
    ];
    "partial_dimension_omission", [
      Alcotest.test_case "E287 partial omit E[a] (rank 2) is located" `Quick test_partial_dimension_omission_e287_with_loc;
      Alcotest.test_case "bare name E sums all dims" `Quick test_bare_name_sums_all_dims_ok;
      Alcotest.test_case "full index E[a, e1] resolves" `Quick test_full_index_resolves_ok;
      Alcotest.test_case "explicit sum(s in latent_stage, E[a, s])" `Quick test_explicit_marginalization_sum_ok;
      Alcotest.test_case "single-dim FOI sum(b, C[a,b]*I[b]/N[b])" `Quick test_single_dim_foi_pattern_ok;
    ];
    "declaration_names", [
      Alcotest.test_case "E278 duplicate parameter beta" `Quick test_duplicate_parameter_rejected;
      Alcotest.test_case "E278 duplicate let k" `Quick test_duplicate_let_rejected;
      Alcotest.test_case "E278 cross-namespace param+let N" `Quick test_cross_namespace_param_and_let_rejected;
      Alcotest.test_case "E278 cross-namespace expanded name R0_a" `Quick test_cross_namespace_expanded_name_rejected;
    ];
    "init_membership", [
      Alcotest.test_case "E277 bare stratified init S" `Quick test_init_bare_stratified_rejected;
      Alcotest.test_case "E277 unknown compartment init X[child]" `Quick test_init_unknown_compartment_rejected;
      Alcotest.test_case "concrete cell init S[child] ok" `Quick test_init_concrete_cell_ok;
      Alcotest.test_case "single diagnostic for one root cause" `Quick test_init_bare_stratified_single_diagnostic;
      Alcotest.test_case "init on an unread dimension reports the file" `Quick test_init_on_unread_dimension_reports_the_file;
      Alcotest.test_case "action target on an unread dimension reports the file" `Quick test_action_target_on_unread_dimension_reports_the_file;
    ];
    "init_laws", [
      Alcotest.test_case "all four laws compile" `Quick
        test_init_law_poisson_binomial_negbin_and_normal_compile;
      Alcotest.test_case "neg_binomial compiles" `Quick
        test_init_law_neg_binomial_compiles;
      Alcotest.test_case "law arguments carry a gradient" `Quick
        test_init_law_arguments_carry_a_gradient;
      Alcotest.test_case "E343 observation-only family" `Quick
        test_init_law_observation_only_family_rejected;
      Alcotest.test_case "gh#1337: E343 diagnostic_test" `Quick
        test_init_law_diagnostic_test_rejected;
      Alcotest.test_case "E344 normal on an integer compartment" `Quick
        test_init_law_continuous_on_integer_rejected;
      Alcotest.test_case "E344 poisson on a real compartment" `Quick
        test_init_law_count_on_real_rejected;
      Alcotest.test_case "E344 binomial p must be a probability" `Quick
        test_init_law_binomial_p_must_be_a_probability;
      Alcotest.test_case "E345 law on the balance target" `Quick
        test_init_law_on_balance_target_rejected;
      Alcotest.test_case "E250 missing law argument" `Quick
        test_init_law_missing_argument_rejected;
    ];
    "init_dependency_order", [
      Alcotest.test_case "E515 cycle names the loop" `Quick test_init_dependency_cycle_rejected;
      Alcotest.test_case "E515 hint says chain not loop" `Quick test_init_dependency_cycle_hint_says_chain_not_loop;
      Alcotest.test_case "a chain of init references compiles" `Quick test_init_chain_is_accepted;
      Alcotest.test_case "a binding cycle in closed is named, not a stack overflow (gh#1219)" `Quick test_init_closed_binding_cycle_is_named;
      Alcotest.test_case "hoisted binding order follows section order (gh#1222)" `Quick test_hoisted_binding_order_follows_section_order;
      Alcotest.test_case "a binding cycle in binding_reach is named (gh#1219)" `Quick test_binding_reach_cycle_is_named;
      Alcotest.test_case "ic_grad differentiates the closed expression" `Quick test_ic_grad_differentiates_the_closed_expression;
    ];
    "iso_date_validation", [
      Alcotest.test_case "E223 invalid day 2020-02-30" `Quick test_date_invalid_day_rejected;
      Alcotest.test_case "E223 invalid month 2020-13-01" `Quick test_date_invalid_month_rejected;
      Alcotest.test_case "leap-year Feb 29 2020 ok" `Quick test_date_feb29_leap_year_ok;
      Alcotest.test_case "E223 non-leap Feb 29 2021" `Quick test_date_feb29_non_leap_year_rejected;
    ];
    "golden", [
      Alcotest.test_case "sir_basic"      `Quick (test_golden "sir_basic");
      Alcotest.test_case "death_fraction_window" `Quick (test_golden "death_fraction_window");
      Alcotest.test_case "death_fraction_flow_bindings" `Quick (test_golden "death_fraction_flow_bindings");
      Alcotest.test_case "sir_demography" `Quick (test_golden "sir_demography");
      Alcotest.test_case "seir_age"       `Quick (test_golden "seir_age");
      Alcotest.test_case "sir_five_age"   `Quick (test_golden "sir_five_age");
      Alcotest.test_case "seir_erlang"        `Quick (test_golden "seir_erlang");
      Alcotest.test_case "seir_erlang_staged" `Quick (test_golden "seir_erlang_staged");
      Alcotest.test_case "seir_erlang_via"    `Quick (test_golden "seir_erlang_via");
      Alcotest.test_case "sir_coupling"       `Quick (test_golden "sir_coupling");
      Alcotest.test_case "sir_two_patch"      `Quick (test_golden "sir_two_patch");
      Alcotest.test_case "sir_spatial_where"  `Quick (test_golden "sir_spatial_where");
      Alcotest.test_case "seir_vaccine"            `Quick (test_golden "seir_vaccine");
      Alcotest.test_case "seir_vaccine_seasonal"   `Quick (test_golden "seir_vaccine_seasonal");
      Alcotest.test_case "polio_age"               `Quick (test_golden "polio_age");
      Alcotest.test_case "polio_spatial_5"         `Quick (test_golden "polio_spatial_5");
      Alcotest.test_case "seir_seasonal_patch"     `Quick (test_golden "seir_seasonal_patch");
      Alcotest.test_case "ross_macdonald"          `Quick (test_golden "ross_macdonald");
      (* A committed golden .camdl + .ir.json gets compile-and-roundtrip
         coverage only when it is registered here; an unregistered
         golden lets a regression in its path (the overdispersed-to-IR
         lowering, the multi-species model) ship without signal. *)
      Alcotest.test_case "sir_overdispersion"      `Quick (test_golden "sir_overdispersion");
      Alcotest.test_case "sir_reservoir"           `Quick (test_golden "sir_reservoir");
      Alcotest.test_case "sir_priors"              `Quick (test_golden "sir_priors");
      Alcotest.test_case "sir_init_table"          `Quick (test_golden "sir_init_table");
      Alcotest.test_case "init_laws"               `Quick (test_golden "init_laws");
      Alcotest.test_case "init_dependency_order"   `Quick (test_golden "init_dependency_order");
      Alcotest.test_case "sir_patches_5"           `Quick (test_golden "sir_patches_5");
      Alcotest.test_case "sir_spatial_sum"         `Quick (test_golden "sir_spatial_sum");
      Alcotest.test_case "sir_dim_annotated"       `Quick (test_golden "sir_dim_annotated");
      Alcotest.test_case "seir_observations"       `Quick (test_golden "seir_observations");
      Alcotest.test_case "seir_defines_adj"        `Quick (test_golden "seir_defines_adj");
      Alcotest.test_case "seir_defines_patch"      `Quick (test_golden "seir_defines_patch");
      Alcotest.test_case "seir_spatial_5_inference" `Quick (test_golden "seir_spatial_5_inference");
      Alcotest.test_case "malaria_two_species"     `Quick (test_golden "malaria_two_species");
      Alcotest.test_case "seir_age_table_rates"    `Quick (test_golden "seir_age_table_rates");
      Alcotest.test_case "sia_anchored_dates"      `Quick (test_golden "sia_anchored_dates");
      Alcotest.test_case "sia_instance_enable"     `Quick (test_golden "sia_instance_enable");
    ];
    "table_lookup_flattening", [
      Alcotest.test_case "single index per lookup" `Quick test_table_lookup_single_index;
      Alcotest.test_case "infection_child row 0"   `Quick test_infection_child_indices;
      Alcotest.test_case "infection_adult row 1"   `Quick test_infection_adult_indices;
    ];
    "constant_fold", [
      Alcotest.test_case "sparse ring FOI Reduce P=4 collapses to k=2"
        `Quick test_constant_fold_collapses_sparse_foi_reduce;
      Alcotest.test_case "constant_fold: zero cells drop in either spelling (gh#1217)"
        `Quick test_constant_fold_drops_zero_cells_in_either_spelling;
      Alcotest.test_case "constant_fold: no general 0 / x rule (gh#1217)"
        `Quick test_constant_fold_keeps_a_zero_numerator_division;
    ];
    "no_state_grad", [
      Alcotest.test_case "--no-state-grad drops rate_state_grad, keeps rate_grad + rate (gh#439)"
        `Quick test_no_state_grad_gates_state_jacobian;
    ];
    "beta_likelihood", [
      Alcotest.test_case "beta(mean, concentration) compiles to Ir.Beta (gh#440)"
        `Quick test_beta_likelihood_compiles;
    ];
    "licm", [
      Alcotest.test_case "invariant/variant classification (Dt/Time/forcing/state are variant)"
        `Quick test_licm_invariant_classification;
      Alcotest.test_case "table-cell invariance (state-dependent inline cell is variant)"
        `Quick test_licm_table_cell_invariance;
      Alcotest.test_case "cost threshold (transcendental/Pow/Reduce worth hoisting)"
        `Quick test_licm_cost_threshold;
      Alcotest.test_case "hoists the in-model kernel into per_eval bindings"
        `Quick test_licm_hoists_kernel;
    ];
    "binding_param_free_invariant", [
      Alcotest.test_case "references_param on hand-built exprs"
        `Quick test_references_param_primitive;
      Alcotest.test_case "spatial model with hoisted N[l] compiles (no E512)"
        `Quick test_binding_invariant_clean_on_spatial;
      Alcotest.test_case "poisoned binding (Param spliced in) raises E512"
        `Quick test_binding_invariant_catches_poisoned_binding;
      Alcotest.test_case "a typed constant let is a constant, not a parameter (no E512)"
        `Quick test_typed_const_let_is_a_constant_not_a_parameter;
    ];
    "cost_report", [
      Alcotest.test_case "sparse-ring numbers are sane (Reduce 16→8, reuse, dups)"
        `Quick test_cost_report_numbers_sane;
      Alcotest.test_case "renders to a buffer without raising"
        `Quick test_cost_report_renders_without_raising;
      Alcotest.test_case "1 - exp(x) hazard idiom detected"
        `Quick test_cost_report_hazard_idiom_detected;
    ];
    "min_max", [
      Alcotest.test_case "min/max wire to BinOp Min/Max" `Quick test_min_max_wire_to_binop;
    ];
    "comparison_ops", [
      Alcotest.test_case "comparison in rate expr" `Quick test_comparison_in_rate;
    ];
    "output_schedule", [
      Alcotest.test_case "format and step when output block present" `Quick test_output_format_from_decl;
      Alcotest.test_case "default step=1.0 with no output block"    `Quick test_output_step_default;
      Alcotest.test_case "unanchored t_start=0 → output.start=0.0 (no regression)"
        `Quick test_output_default_start_unanchored_stays_zero;
      Alcotest.test_case "anchored t_start<0 → output.start covers full integration window"
        `Quick test_output_default_start_anchored_negative_t_start;
      Alcotest.test_case "anchored t_start>0 → output.start = t_start (window is [from, to])"
        `Quick test_output_default_start_anchored_positive_t_start;
      Alcotest.test_case "every = E → OutRegular step" `Quick test_output_every_explicit;
      Alcotest.test_case "every = 0.5 → sub-unit cadence" `Quick test_output_every_subunit;
      Alcotest.test_case "at = [...] → OutAtTimes" `Quick test_output_at_times;
      Alcotest.test_case "format = parquet" `Quick test_output_format_parquet;
      Alcotest.test_case "every and at conflict → error" `Quick test_output_every_and_at_conflict;
      Alcotest.test_case "obs.start = output.start = t_start (A.2 lowering agreement guard)"
        `Quick test_obs_output_start_agrees;
      Alcotest.test_case "stratified obs header emits (dim,level) stratum + serde round-trip"
        `Quick test_stratified_observation_emits_stratum;
    ];
    "parameterised_tables", [
      Alcotest.test_case "param survives as Ir.Param" `Quick test_parameterised_table;
    ];
    "dim_separator", [
      Alcotest.test_case "old `*` and `×` table declarations both emit E128"
        `Quick test_dim_sep_asterisk_equals_cross;
    ];
    "flow_arrow", [
      Alcotest.test_case "ASCII `-->` and Unicode `→` yield byte-identical IR"
        `Quick test_flow_arrow_unicode_equals_ascii;
    ];
    "table_unit_conversion", [
      Alcotest.test_case "'years table scales to days"
        `Quick test_table_years_annotation_scales_to_days;
      Alcotest.test_case "'per_day table scales to model 'weeks unit"
        `Quick test_table_per_day_annotation_with_weeks_unit;
      Alcotest.test_case "read() path also scales unit-annotated values"
        `Quick test_table_read_path_scales_unit;
      Alcotest.test_case "no unit annotation leaves values untouched"
        `Quick test_table_no_unit_annotation_leaves_values_alone;
    ];
    "emit_deps_read_closure", [
      Alcotest.test_case "compile_with_reads records the distinct read() files"
        `Quick test_emit_deps_records_read_closure;
      Alcotest.test_case "no read() → empty closure (negative control)"
        `Quick test_emit_deps_empty_when_no_reads;
    ];
    "table_read_header_gh144", [
      Alcotest.test_case "leading # comment block is skipped before header"
        `Quick test_table_read_skips_leading_comment;
      Alcotest.test_case "malformed header (missing columns) is E383, not a crash"
        `Quick test_table_read_malformed_header_e221;
      Alcotest.test_case "scalar read() (0-dim table) is E222 naming the parameter seam"
        `Quick test_scalar_read_table_e222;
    ];
    "table_cell_type_annotation_gh32", [
      Alcotest.test_case "rate 'per_day parses + stamps IR.kind"
        `Quick test_table_cell_type_rate_parses_and_stamps_ir;
      Alcotest.test_case "probability kind parses"
        `Quick test_table_cell_type_probability_parses;
      Alcotest.test_case "missing cell kind is refused with E128"
        `Quick test_table_no_cell_type_annotation_remains_none;
      Alcotest.test_case "instant cells: ISO dates resolve via origin"
        `Quick test_table_cell_kind_instant_resolves_dates;
      Alcotest.test_case "instant date cell without origin is E209"
        `Quick test_table_cell_kind_instant_needs_origin;
      Alcotest.test_case "dim-check passes with rate-typed table in rate position"
        `Quick test_table_cell_type_dim_check_passes_in_rate_position;
      Alcotest.test_case "kind survives JSON serde round-trip"
        `Quick test_table_cell_type_ir_round_trips_through_serde;
    ];
    "spec_claims_v1", [
      Alcotest.test_case "§9 let binding is extracted into model.bindings (P3.1, Fix B)"
        `Quick test_let_binding_is_extracted;
      Alcotest.test_case "§5 stratify expands N × |dim| compartments (P3.2)"
        `Quick test_stratification_compartment_count;
      Alcotest.test_case "§13.1 incidence positional ≡ named projection (P3.5)"
        `Quick test_incidence_positional_and_named_produce_equal_projections;
      Alcotest.test_case "§14 consecutive(k) → k-1 adjacent pairs (P3.4)"
        `Quick test_consecutive_pair_count;
    ];
    "transition_families", [
      Alcotest.test_case "E422 family ignoring its binder (gh#482)"
        `Quick test_tfam_unused_binder_rejected;
      Alcotest.test_case "E422 branching family ignoring its binder (gh#482)"
        `Quick test_tfam_unused_binder_branches_rejected;
      Alcotest.test_case "E422 names only the idle binder (gh#482)"
        `Quick test_tfam_names_only_the_idle_binder;
      Alcotest.test_case "E422 guard leaving two identical members (gh#482)"
        `Quick test_tfam_guard_leaving_two_identical_rejected;
      Alcotest.test_case "guard leaving one member compiles (gh#482)"
        `Quick test_tfam_guard_leaving_one_compiles;
      Alcotest.test_case "binder in rate, coinciding table entries (gh#482)"
        `Quick test_tfam_binder_in_rate_coinciding_table_compiles;
      Alcotest.test_case "E422 used binder plus unused binder (gh#482)"
        `Quick test_tfam_used_coinciding_and_unused_binder_rejected;
      Alcotest.test_case "binder in an indexed parameter compiles (gh#482)"
        `Quick test_tfam_binder_in_parameter_compiles;
      Alcotest.test_case "earlier error does not also report E422 (gh#482)"
        `Quick test_tfam_earlier_error_no_e422;
    ];
    "interventions", [
      Alcotest.test_case "intervention expansion" `Quick test_intervention_expansion;
      Alcotest.test_case "transfer(count = N, ...) parses + emits AbsoluteTransfer (gh#49)"
        `Quick test_intervention_transfer_count_kwarg;
      Alcotest.test_case "transfer(count + fraction) rejected as mutually exclusive (gh#49)"
        `Quick test_intervention_transfer_count_and_fraction_rejected;
      Alcotest.test_case "block set keeps all assignments (multi-set)"
        `Quick test_intervention_multi_set;
      Alcotest.test_case "E296 block intervention with no action rejected"
        `Quick test_intervention_no_action;
      Alcotest.test_case "check does not build the state Jacobian"
        `Quick test_check_skips_state_jacobian;
      Alcotest.test_case "indexed set family expands one set per cell"
        `Quick test_indexed_set_family_expands_per_cell;
      Alcotest.test_case "indexed set family: where filters instances"
        `Quick test_indexed_set_where_filters;
      Alcotest.test_case "indexed set family: literal compartment target"
        `Quick test_indexed_set_literal_compartment;
      Alcotest.test_case "indexed set family: named indices placed by dimension"
        `Quick test_indexed_set_named_indices;
      Alcotest.test_case "indexed set family: E326 on mixed indices"
        `Quick test_indexed_set_mixed_indices_rejected;
      Alcotest.test_case "indexed set family: E265 when a dimension is left unindexed"
        `Quick test_indexed_set_underindexed_rejected;
      Alcotest.test_case "indexed add family expands one add per cell"
        `Quick test_indexed_add_family;
      Alcotest.test_case "E265 set on a bare stratified family (gh#461)"
        `Quick test_set_bare_stratified_target_rejected;
      Alcotest.test_case "E265 add to an undeclared compartment (gh#461)"
        `Quick test_add_unknown_target_rejected;
      Alcotest.test_case "E265 add to a bare stratified family (gh#461)"
        `Quick test_add_bare_stratified_target_rejected;
      Alcotest.test_case "valid set/add targets still compile (gh#461)"
        `Quick test_action_targets_valid_still_compile;
      Alcotest.test_case "E265 add in an events block (gh#461)"
        `Quick test_event_add_unknown_target_rejected;
      Alcotest.test_case "bare stratified transfer expands per stratum (gh#460)"
        `Quick test_bare_stratified_transfer_expands_per_stratum;
      Alcotest.test_case "bare stratified transfer, 2 dimensions (gh#460)"
        `Quick test_bare_stratified_transfer_two_dimensions;
      Alcotest.test_case "E237 transfer endpoint shape mismatch (gh#460)"
        `Quick test_stratified_transfer_shape_mismatch_rejected;
      Alcotest.test_case "E237 different dims sharing level names (gh#460)"
        `Quick test_transfer_shared_level_names_across_dimensions_rejected;
      Alcotest.test_case "missing transfer `from` on a stratified model: no E237 cascade (gh#460)"
        `Quick test_missing_transfer_from_no_shape_cascade;
      Alcotest.test_case "E238 bare stratified transfer with count (gh#460)"
        `Quick test_bare_stratified_transfer_count_rejected;
      Alcotest.test_case "E239 bare endpoint inside an indexed family (gh#460)"
        `Quick test_indexed_family_bare_endpoint_rejected;
      Alcotest.test_case "E421 family ignoring its binder: transfer (gh#482)"
        `Quick test_family_unused_binder_transfer_rejected;
      Alcotest.test_case "E421 family ignoring its binder: event add (gh#482)"
        `Quick test_family_unused_binder_event_add_rejected;
      Alcotest.test_case "E421 family ignoring its binder: set (gh#482)"
        `Quick test_family_unused_binder_set_rejected;
      Alcotest.test_case "E421 family ignoring its binder: reactive (gh#482)"
        `Quick test_family_unused_binder_reactive_rejected;
      Alcotest.test_case "E421 names only the idle binder (gh#482)"
        `Quick test_family_partially_used_binders_name_the_idle_one;
      Alcotest.test_case "family binder used only in schedule compiles (gh#482)"
        `Quick test_family_binder_in_schedule_compiles;
      Alcotest.test_case "family guard leaving one instance compiles (gh#482)"
        `Quick test_family_guard_leaving_one_instance_compiles;
      Alcotest.test_case "E421 guard leaving two identical members (gh#482)"
        `Quick test_family_guard_leaving_two_identical_rejected;
      Alcotest.test_case "E239 does not also report E421 (gh#482)"
        `Quick test_family_e239_does_not_also_report_e421;
      Alcotest.test_case "E237 single-level dimensions still compared (gh#460)"
        `Quick test_transfer_single_level_dimensions_rejected;
      Alcotest.test_case "indexed cell into unstratified compiles (gh#460)"
        `Quick test_transfer_indexed_cell_into_unstratified_compiles;
      Alcotest.test_case "transfer into a staged compartment enters stage 1"
        `Quick test_transfer_into_a_staged_compartment_enters_stage_one;
      Alcotest.test_case "events {} bare stratified transfer expands (gh#460)"
        `Quick test_event_bare_stratified_transfer_expands;
      Alcotest.test_case "binder-indexed family emits one transfer each (gh#460)"
        `Quick test_indexed_family_indexed_endpoints_still_compile;
      Alcotest.test_case "unstratified transfer unchanged (gh#460)"
        `Quick test_unstratified_transfer_unchanged;
      Alcotest.test_case "unstratified count transfer still allowed (gh#460)"
        `Quick test_unstratified_transfer_count_still_allowed;
      Alcotest.test_case "explicitly indexed transfer unchanged (gh#460)"
        `Quick test_explicitly_indexed_transfer_unchanged;
      Alcotest.test_case "missing transfer `from` stays one diagnostic (gh#461)"
        `Quick test_missing_transfer_from_single_diagnostic;
    ];
    "indexed reference arity", [
      Alcotest.test_case "indexed let over-index rejected (E299)"
        `Quick test_indexed_let_arity;
      Alcotest.test_case "indexed forcing over-index rejected (E299)"
        `Quick test_indexed_forcing_arity;
      Alcotest.test_case "indexed param over-index rejected (E299)"
        `Quick test_indexed_param_arity;
    ];
    "anchored simulate horizon (gh#616)", [
      Alcotest.test_case "to = last_obs + 4 'weeks bakes NaN + the anchor"
        `Quick test_anchored_horizon_bakes_nan;
      Alcotest.test_case "a literal horizon carries no anchor"
        `Quick test_literal_horizon_carries_no_anchor;
      Alcotest.test_case "from = first_obs - 7 'days bakes NaN starts + the anchor"
        `Quick test_anchored_start_bakes_nan;
      Alcotest.test_case "a scenario may anchor its own horizon"
        `Quick test_anchored_scenario_horizon;
      Alcotest.test_case "recurring without `to` under an anchor (E336)"
        `Quick test_recurring_without_to_under_anchor_rejected;
      Alcotest.test_case "recurring WITH `to` under an anchor is accepted"
        `Quick test_recurring_with_explicit_to_under_anchor_ok;
      Alcotest.test_case "`every … at day …` under an anchor (E337)"
        `Quick test_every_at_day_under_anchor_rejected;
      Alcotest.test_case "reactive policy under an anchor (E338)"
        `Quick test_reactive_under_anchor_rejected;
    ];
    "anchored forcing breakpoints (gh#616)", [
      Alcotest.test_case "breakpoints accept last_obs ± a constant duration"
        `Quick test_anchored_breakpoints;
      Alcotest.test_case "an anchor in `values` stays an unknown name (E100)"
        `Quick test_anchor_in_values_is_unknown;
      Alcotest.test_case "bare-number offset on a breakpoint rejected (E335)"
        `Quick test_anchored_breakpoint_bare_offset_rejected;
      Alcotest.test_case "anchor in a larger expression rejected (E335)"
        `Quick test_anchored_breakpoint_arithmetic_rejected;
    ];
    "declaration name collisions", [
      Alcotest.test_case "stratified compartment base name vs let (E278)"
        `Quick test_stratified_base_name_collision;
    ];
    "reactive_interventions", [
      Alcotest.test_case "observed() (no window) lowers to Latest + defaults"
        `Quick test_reactive_observed_is_latest;
      Alcotest.test_case "E106 the removed `scope` key is rejected with a migration"
        `Quick test_reactive_scope_key_removed;
      Alcotest.test_case "E278 observed() in a rate is rejected"
        `Quick test_reactive_observed_in_rate_rejected;
      Alcotest.test_case "E279 unknown observation stream is rejected"
        `Quick test_reactive_unknown_stream_rejected;
      Alcotest.test_case "E276 once=true + cooldown is rejected"
        `Quick test_reactive_once_with_cooldown_rejected;
      Alcotest.test_case "E274 negative after is rejected"
        `Quick test_reactive_negative_after_rejected;
      Alcotest.test_case "E274 negative window is rejected"
        `Quick test_reactive_negative_window_rejected;
      Alcotest.test_case "gh#1321 E378 non-constant threshold"
        `Quick test_gh1321_nonconstant_threshold_is_e378;
      Alcotest.test_case "gh#1326 a constant let threshold is its value"
        `Quick test_gh1326_constant_let_threshold;
      Alcotest.test_case "gh#1321 E377 unindexed stratified stoichiometry"
        `Quick test_gh1321_unindexed_stoich_is_e377;
      Alcotest.test_case "gh#1327 E377 names and locates the transition"
        `Quick test_gh1327_unindexed_stoich_located;
      Alcotest.test_case "gh#1321 E272 bare `at` hint suggests a form that compiles"
        `Quick test_gh1321_bare_at_hint_compiles;
      Alcotest.test_case "gh#1101 E321 calendar window/after/cooldown under an origin"
        `Quick test_gh1101_calendar_trigger_durations_rejected;
      Alcotest.test_case "gh#1101 fixed trigger durations, or unanchored, still compile"
        `Quick test_gh1101_fixed_trigger_durations_ok;
      Alcotest.test_case "E273 non-comparison when is rejected"
        `Quick test_reactive_non_comparison_when_rejected;
      Alcotest.test_case "E001 .rolling() method syntax is unsupported"
        `Quick test_reactive_rolling_method_unsupported;
      Alcotest.test_case "E100 unknown action target is rejected (shared resolver)"
        `Quick test_reactive_unknown_action_target_rejected;
    ];
    "recurring_interventions", [
      Alcotest.test_case "transfer(...) { every, from, to }"     `Quick test_recurring_block_transfer;
      Alcotest.test_case "kwargs accepted in any order"             `Quick test_recurring_kwargs_any_order;
      Alcotest.test_case "unit conversion applies to interval args" `Quick test_recurring_unit_conversion;
      Alcotest.test_case "add(...) { every, from, to } in events" `Quick test_recurring_add_action;
      Alcotest.test_case "from / to default to simulation bounds" `Quick test_recurring_default_from_until;
      Alcotest.test_case "at [...] form still compiles (regression)" `Quick test_recurring_at_times_still_works;
      Alcotest.test_case "E213 block transition missing rate is rejected" `Quick test_block_transition_missing_rate_e213;
      Alcotest.test_case "E240 every = 0 is rejected"               `Quick test_recurring_e240_zero_every;
      Alcotest.test_case "E241 from > to is rejected"            `Quick test_recurring_e241_inverted_range;
      Alcotest.test_case "E242 expanded schedule too long"          `Quick test_recurring_e242_schedule_too_long;
    ];
    "scenario_extends", [
      Alcotest.test_case "child inherits parent set values"          `Quick test_extends_inherits_set_values;
      Alcotest.test_case "child overrides parent key"                `Quick test_extends_child_overrides_key;
      Alcotest.test_case "enable: parent + child, dedup"             `Quick test_extends_enable_append_dedup;
      Alcotest.test_case "three-level chain a -> b -> c"             `Quick test_extends_three_level_chain;
      Alcotest.test_case "scale interacts with parent's set"         `Quick test_extends_scale_interaction;
      Alcotest.test_case "child references parent's resolved value"  `Quick test_extends_child_references_parent_value;
      Alcotest.test_case "E353 cycle detected with chain in message" `Quick test_extends_e353_cycle;
      Alcotest.test_case "E354 unknown parent + edit-distance hint"  `Quick test_extends_e354_unknown_with_suggestion;
      Alcotest.test_case "E355 chain depth > 5 errors"               `Quick test_extends_e355_depth_exceeds;
      (* gh#115 — scenario field name validation *)
      Alcotest.test_case "E267 scenario enable typo"   `Quick test_scenario_enable_unknown_intervention_is_e267;
      Alcotest.test_case "E267 scenario disable typo"  `Quick test_scenario_disable_unknown_intervention_is_e267;
      Alcotest.test_case "E268 scenario set typo"      `Quick test_scenario_set_unknown_param_is_e268;
      Alcotest.test_case "E268 scenario scale typo"    `Quick test_scenario_scale_unknown_param_is_e268;
      Alcotest.test_case "E269 scenario compose typo"  `Quick test_scenario_compose_unknown_scenario_is_e269;
      Alcotest.test_case "E291 scenario named fitted reserved" `Quick test_scenario_named_fitted_is_reserved_e291;
      Alcotest.test_case "gh#1203 bare enable → E123"   `Quick test_scenario_bare_enable_is_e123;
      Alcotest.test_case "gh#1203 bare disable → E123"  `Quick test_scenario_bare_disable_is_e123;
      Alcotest.test_case "gh#1203 bare compose → E123"  `Quick test_scenario_bare_compose_is_e123;
      Alcotest.test_case "gh#1203 non-name member → E123" `Quick test_scenario_list_non_name_is_e123;
      Alcotest.test_case "gh#1203 E123 located"          `Quick test_scenario_bare_enable_is_located;
      Alcotest.test_case "gh#1203 `x = { … }` → E124"   `Quick test_scenario_unknown_block_key_is_e124;
      Alcotest.test_case "gh#1203 bracketed lists compile" `Quick test_scenario_bracketed_lists_still_compile;
      Alcotest.test_case "scenario enable known name"  `Quick test_scenario_enable_known_intervention_compiles;
      Alcotest.test_case "gh#130 enable expanded instance"  `Quick test_scenario_enable_expanded_instance_compiles;
      Alcotest.test_case "gh#130 disable expanded instance" `Quick test_scenario_disable_expanded_instance_compiles;
      Alcotest.test_case "gh#130 bogus instance still E267"  `Quick test_scenario_enable_bogus_instance_still_e267;
      Alcotest.test_case "W310 fires on append-dedup collision"      `Quick test_extends_w310_on_enable_dedup;
    ];
    "l401_lint", [
      Alcotest.test_case "L401 fires on fixed time literal"          `Quick test_l401_fires_on_fixed_time_literal;
      Alcotest.test_case "L401 quiet when dt primitive used"         `Quick test_l401_no_fire_when_dt_used;
      Alcotest.test_case "L401 quiet on unit conversion (no exp)"    `Quick test_l401_no_fire_on_unit_conversion;
    ];
    "l403_lint", [
      Alcotest.test_case "L403 fires on div-conversion"              `Quick test_l403_fires_on_div_conversion;
      Alcotest.test_case "L403 fires on reciprocal-mul"              `Quick test_l403_fires_on_reciprocal_mul;
      Alcotest.test_case "L403 quiet on plain forcing use"          `Quick test_l403_no_fire_on_plain_use;
      Alcotest.test_case "L403 quiet on 'ratio / 'count forcing"    `Quick test_l403_no_fire_on_non_rate_forcing;
      Alcotest.test_case "L403 quiet without a rate forcing"        `Quick test_l403_no_fire_on_unrelated_div;
      Alcotest.test_case "L403 fires via hoisted binding"           `Quick test_l403_fires_via_hoisted_binding;
      Alcotest.test_case "L403 quiet on same-unit rate forcing"     `Quick test_l403_no_fire_on_same_unit_forcing;
      Alcotest.test_case "L403 quiet on structural divisor"         `Quick test_l403_no_fire_on_structural_divisor;
      Alcotest.test_case "gh#345 indexed file-backed forcing"       `Quick test_gh345_indexed_file_backed_forcing;
      Alcotest.test_case "external forcing records what to read"     `Quick test_external_forcing_records_what_to_read;
      Alcotest.test_case "gh#345 table-backed forcing"              `Quick test_gh345_table_backed_forcing;
      Alcotest.test_case "gh#345 table forcing unaccounted dim"     `Quick test_gh345_table_unaccounted_dim_rejected;
      Alcotest.test_case "table forcing: repeated dim is positional" `Quick test_table_forcing_repeated_dim_positional;
      Alcotest.test_case "table forcing: repeated dim under-indexed" `Quick test_table_forcing_repeated_dim_underindexed_rejected;
    ];
    "compile_outcome", [
      Alcotest.test_case "clean model returns Some value, no errors" `Quick test_compile_outcome_clean_returns_value;
      Alcotest.test_case "late error is a value, not a raise"        `Quick test_compile_outcome_late_error_is_value_not_raise;
    ];
    "simulate_horizon_gh453", [
      Alcotest.test_case "E602: from > to" `Quick test_gh453_reversed_horizon_is_e602;
      Alcotest.test_case "E602: from == to" `Quick test_gh453_empty_horizon_is_e602;
      Alcotest.test_case "E602: reversed dates, hint says swapped" `Quick test_gh453_reversed_dates_is_e602;
      Alcotest.test_case "forward horizons (numeric, dates, calendar) compile" `Quick test_gh453_forward_horizons_compile;
      Alcotest.test_case "E602 is located at `to = ...`" `Quick test_gh453_horizon_error_is_located_at_to;
    ];
    "diagnostic_locations", [
      Alcotest.test_case "decl-keyed validate error carries a loc"   `Quick test_validate_decl_error_has_location;
      Alcotest.test_case "reference validate error carries a loc"    `Quick test_validate_reference_error_has_location;
      Alcotest.test_case "dimcheck error carries a loc"              `Quick test_dimcheck_error_has_location;
      Alcotest.test_case "lint warning carries a loc"                `Quick test_lint_warning_has_location;
      Alcotest.test_case "transition diagnostic on its own line (gh#501)" `Quick test_gh501_transition_diagnostic_on_its_own_line;
      Alcotest.test_case "dimcheck diagnostic on its own line (gh#674)" `Quick test_gh674_dimcheck_diagnostic_on_its_own_line;
      Alcotest.test_case "observation diagnostic on its own line (gh#501)" `Quick test_gh501_observation_diagnostic_on_its_own_line;
    ];
    "trig_primitives", [
      Alcotest.test_case "pi resolves to Const ≈ π"                 `Quick test_trig_pi_resolves_to_const;
      Alcotest.test_case "cos(dimensionless) compiles"              `Quick test_trig_cos_compiles_and_dimchecks;
      Alcotest.test_case "cos(t) rejected with E301"                `Quick test_trig_cos_rejects_dimensional_arg;
      Alcotest.test_case "autodiff emits rate_grad for sin(...)"    `Quick test_trig_autodiff_matches_finite_diff;
      Alcotest.test_case "mean-field: param-free global sum hoists to a binding" `Quick test_meanfield_global_sum_is_hoisted;
      Alcotest.test_case "mean-field: param-bearing let still refuses to hoist" `Quick test_param_bearing_let_still_refuses_to_hoist;
      Alcotest.test_case "mean-field: rate_grad drops params absent from the rate" `Quick test_meanfield_grad_drops_unrelated_params;
      Alcotest.test_case "a let reading a param-valued table keeps its gradient" `Quick test_let_reading_param_valued_table_keeps_its_gradient;
      Alcotest.test_case "a let reading a param-coefficient forcing keeps its gradient" `Quick test_let_reading_param_coefficient_forcing_keeps_its_gradient;
      Alcotest.test_case "autodiff: Σ of zero derivatives folds to a genuine zero" `Quick test_reduce_of_zeros_folds_to_genuine_zero;
      Alcotest.test_case "autodiff: Σ with a live summand is not over-folded" `Quick test_reduce_partial_zeros_keeps_live_terms;
      Alcotest.test_case "rate_state_grad: ∂/∂compartment emits nonzero comps (gh#275)" `Quick test_rate_state_grad_smooth;
      Alcotest.test_case "rate_state_grad: nonsmooth-of-state (floor) is refused (gh#275)" `Quick test_rate_state_grad_nonsmooth_refused;
      Alcotest.test_case "state grad counts a repeated PopSum member" `Quick test_rate_state_grad_counts_repeated_popsum_member;
      Alcotest.test_case "simplify_fixpoint terminates on a NaN constant" `Quick test_simplify_fixpoint_terminates_on_nan;
      Alcotest.test_case "simplify does not fold literals to a non-finite value (gh#1207)" `Quick test_simplify_does_not_fold_to_non_finite;
      Alcotest.test_case "E520: a non-finite literal sub-expression (gh#1207)" `Quick test_non_finite_literal_is_e520;
      Alcotest.test_case "E520 is not raised for finite or non-literal operands" `Quick test_finite_and_non_literal_powers_compile;
      Alcotest.test_case "the IR writer refuses a non-finite Const (gh#1207)" `Quick test_serde_refuses_non_finite_const;
      Alcotest.test_case "E520: a typed let constant that is NaN (gh#1207)" `Quick test_non_finite_typed_let_constant_is_e520;
      Alcotest.test_case "unary minus binds looser than ^: -x^2 is -(x^2)" `Quick test_unary_minus_binds_looser_than_power;
      Alcotest.test_case "the IR writer refuses a non-finite model constant" `Quick test_serde_refuses_non_finite_model_constant;
      Alcotest.test_case "E520: a non-finite literal in a quantity" `Quick test_non_finite_literal_in_quantity_is_e520;
      Alcotest.test_case "constant_fold: an overflow is not folded (gh#1207)" `Quick test_constant_fold_does_not_fold_an_overflow;
      Alcotest.test_case "rate_state_grad: BindingRef inverts to state-bearing (gh#275)" `Quick test_rate_state_grad_through_binding;
      Alcotest.test_case "autodiff: ∂(x^c) is finite at a zero base (gh#952)" `Quick test_pow_grad_constant_exponent_at_zero_base;
      Alcotest.test_case "autodiff: ∂(I^α) is finite at a zero base (gh#952)" `Quick test_pow_grad_parameter_exponent_at_zero_base;
      Alcotest.test_case "autodiff: ∂(I^α)/∂I for α < 1 stays non-finite at 0 (gh#952)" `Quick test_pow_grad_genuine_singularity_stays_nonfinite;
      Alcotest.test_case "autodiff: ∂(f^g), both varying, matches FD (gh#952)" `Quick test_pow_grad_both_sides_vary_matches_finite_difference;
      Alcotest.test_case "projection_state_grad: DerivedExpr ∂/∂compartment emitted (gh#275 §1h)" `Quick test_differentiate_projection_derivedexpr;
      Alcotest.test_case "projection_state_grad: linear projection emits nothing (gh#275 §1h)" `Quick test_differentiate_projection_linear_is_empty;
      Alcotest.test_case "ic_grad: ∂init/∂θ emits nonzero params (gh#275)" `Quick test_ic_grad_parameterized;
      Alcotest.test_case "ic_grad: constant IC has no entries (gh#275)" `Quick test_ic_grad_constant_dropped;
      Alcotest.test_case "action grad: ∂amount/∂θ per smooth action (gh#275 §1g)" `Quick test_action_grad_emitted_per_smooth_action;
      Alcotest.test_case "action grad: reaches the IR with the Rust wire key (gh#275 §1g)" `Quick test_action_grad_reaches_the_ir;
      Alcotest.test_case "ic_grad: floor(param) is a genuine zero, dropped (gh#275)" `Quick test_ic_grad_floor_param_is_genuine_zero;
      Alcotest.test_case "autodiff emits rate_grad for a Fourier coef" `Quick test_fourier_autodiff_emitted;
      Alcotest.test_case "periodic step-value param compiles, gradient is a coded refusal (gh#342)" `Quick test_periodic_forcing_coeff_omitted;
      Alcotest.test_case "structural forcing-coeff param is a compile error (gh#215)" `Quick test_structural_forcing_coeff_errors;
      Alcotest.test_case "periodic-param-in-rate model compiles to IR (gh#215)" `Quick test_periodic_param_in_rate_compiles;
      Alcotest.test_case "pi as parameter name is reserved (E100)"  `Quick test_trig_pi_reserved;
    ];
    "obs_gradient", [
      Alcotest.test_case "obs grad: non-derived projection ⇒ ∂rate/∂rho = projected" `Quick test_obs_grad_nonderived_projection;
      Alcotest.test_case "obs grad: parametric DerivedExpr chain rule (gh#180)" `Quick test_obs_grad_parametric_derived_projection;
      Alcotest.test_case "obs grad: structural-forcing arg ⇒ coded DEUnsupported" `Quick test_obs_grad_structural_forcing_is_coded_refusal;
      Alcotest.test_case "σ² grad: DrawOverdispersed fills sigma_sq_grad" `Quick test_sigma_sq_grad_emitted;
    ];
    "time_functions", [
      Alcotest.test_case "sinusoidal compiles to TimeFunc"       `Quick test_sinusoidal_time_func;
      Alcotest.test_case "EFuncCall in rate emits Ir.TimeFunc"   `Quick test_time_func_in_rate;
      Alcotest.test_case "param arg preserved in time func"      `Quick test_time_func_param_arg;
      Alcotest.test_case "bare func name resolves to Ir.TimeFunc" `Quick test_bare_func_name_in_rate;
      Alcotest.test_case "unknown func call emits E100"          `Quick test_unknown_func_call_e100;
      Alcotest.test_case "gh#314 forcing without lag ⇒ None"     `Quick test_forcing_without_lag_is_none;
      Alcotest.test_case "gh#314 lag = 10 'days ⇒ Some 10.0"     `Quick test_forcing_with_literal_lag;
      Alcotest.test_case "gh#314 lag = tau ⇒ Some (Param tau)"   `Quick test_forcing_with_param_lag;
      Alcotest.test_case "a lag known to be ≥ 0 compiles"        `Quick test_lag_accepted;
      Alcotest.test_case "a negative constant lag is E424"       `Quick test_negative_constant_lag_is_e424;
      Alcotest.test_case "a lag parameter that can be negative is E425" `Quick test_unbounded_param_lag_is_e425;
      Alcotest.test_case "a lag expression of unknown sign is E425" `Quick test_unsigned_lag_expression_is_e425;
      Alcotest.test_case "an indexed family's lag is E425 once" `Quick test_indexed_lag_is_e425_once;
    ];
    "read_long", [
      Alcotest.test_case "1D array from TSV file"            `Quick test_read_long_1d;
      Alcotest.test_case "defines() stratify dimension"      `Quick test_read_long_defines;
      Alcotest.test_case "missing file handled gracefully"   `Quick test_read_long_missing_file;
      Alcotest.test_case "reordered columns succeed by header name" `Quick test_read_header_reordered;
      Alcotest.test_case "mismatched column name → E383"            `Quick test_read_header_mismatch;
    ];
    "indexed_params", [
      Alcotest.test_case "scalar expansion per stratum"      `Quick test_indexed_param_scalar_expansion;
      Alcotest.test_case "variable index in transition rate" `Quick test_indexed_param_variable_index;
      Alcotest.test_case "literal index outside loop"        `Quick test_indexed_param_literal_index;
      Alcotest.test_case "no default → value = 0.0"         `Quick test_indexed_param_no_default;
      Alcotest.test_case "bad index value → E263"            `Quick test_indexed_param_bad_index;
      Alcotest.test_case "let shadows stratum → W103"        `Quick test_indexed_param_shadow_warning;
      Alcotest.test_case "multi-index mu[village,season] → 4 cells" `Quick test_multi_index_param_expansion;
      Alcotest.test_case "multi-index 3-dim → 8 cells"       `Quick test_multi_index_param_3dim;
      Alcotest.test_case "multi-index use mu[v,s] resolves + obs" `Quick test_multi_index_param_use;
      Alcotest.test_case "duplicate dim → E331"              `Quick test_multi_index_dup_dim_e331;
      Alcotest.test_case "unknown dim → E330"                `Quick test_multi_index_unknown_dim_e330;
      Alcotest.test_case "empty-levels dim → E330"           `Quick test_multi_index_empty_dim_e330;
      Alcotest.test_case "multi-index under-index use → E299" `Quick test_multi_index_use_arity_e299;
    ];
    "param_bounds", [
      Alcotest.test_case "scalar param in [lo, hi]"          `Quick test_scalar_bounds;
      Alcotest.test_case "indexed param bounds expand to all strata" `Quick test_indexed_bounds;
    ];
    "shaped_let", [
      Alcotest.test_case "2D matrix literal row-major indexing" `Quick test_shaped_let;
    ];
    "where_guards", [
      Alcotest.test_case "param in where guard → E217"        `Quick test_where_param_in_guard;
      Alcotest.test_case "compartment in where guard → E217"  `Quick test_where_compartment_in_guard;
      Alcotest.test_case "unknown name in where guard → E217"  `Quick test_where_unknown_name_in_guard;
      Alcotest.test_case "unknown name in sum predicate → E217" `Quick test_sum_predicate_unknown_name;
      Alcotest.test_case "param in event where guard → E217"        `Quick test_where_param_in_event_guard;
      Alcotest.test_case "compartment in event where guard → E217"  `Quick test_where_compartment_in_event_guard;
      Alcotest.test_case "param in reactive where guard → E217"     `Quick test_where_param_in_reactive_guard;
      Alcotest.test_case "event where guard still filters"          `Quick test_where_event_guard_still_filters;
      Alcotest.test_case "ivguard filters intervention combos" `Quick test_where_ivguard_filters;
    ];
    "polio_models", [
      Alcotest.test_case "age-targeted SIA targets S_under5 → V_under5" `Quick test_polio_age_sia_targets_under5;
      Alcotest.test_case "spatial where p!=q gives 20 importation transitions" `Quick test_spatial_5_importation_count;
    ];
    "scenario_presets", [
      Alcotest.test_case "with_sia preset_enable = [\"sia_round_1\"]" `Quick test_preset_enable_seir_vaccine;
    ];
    "origin_date", [
      Alcotest.test_case "date() converts to float days since origin" `Quick test_date_to_const;
      Alcotest.test_case "date() without origin → E220"               `Quick test_date_requires_origin;
      Alcotest.test_case "negative lower bound preserved (not floored to 0)" `Quick test_negative_lower_bound;
    ];
    "priors", [
      Alcotest.test_case "~ log_normal(mu, sigma) parses"                `Quick test_prior_log_normal;
      Alcotest.test_case "~ beta(alpha, beta) parses"                    `Quick test_prior_beta;
      Alcotest.test_case "~ gamma(shape, rate) — 'rate' kw allowed"       `Quick test_prior_gamma_with_rate_kwarg;
      Alcotest.test_case "~ half_normal(sigma) parses"                   `Quick test_prior_half_normal;
      Alcotest.test_case "no prior clause → prior = None"                `Quick test_no_prior_is_none;
      Alcotest.test_case "indexed param shares prior across expansion"   `Quick test_indexed_param_shares_prior;
      Alcotest.test_case "E232 unknown distribution — carries param name" `Quick test_unknown_prior_errors;
    ];
    "prior_distributions", [
      Alcotest.test_case "~ uniform(lower, upper) parses + round-trips"  `Quick test_prior_uniform;
      Alcotest.test_case "~ normal(mu, sigma) parses + round-trips"      `Quick test_prior_normal;
      Alcotest.test_case "~ exponential(rate) parses + round-trips"      `Quick test_prior_exponential;
      Alcotest.test_case "~ log_uniform(lower, upper) parses"            `Quick test_prior_log_uniform;
      Alcotest.test_case "E235 log_uniform requires positive bounds"     `Quick test_prior_log_uniform_nonpositive_errors;
      Alcotest.test_case "~ truncated_normal bounds from `in [..]`"      `Quick test_prior_truncated_normal_bounds_from_decl;
      Alcotest.test_case "E285 truncated_normal requires `in [..]`"      `Quick test_prior_truncated_normal_requires_bounds;
      Alcotest.test_case "E286 log_uniform not poolable (no ICE)"        `Quick test_prior_log_uniform_not_poolable;
    ];
    "prior_const_args", [
      Alcotest.test_case "arithmetic of literals evaluates correctly"    `Quick test_prior_arg_arithmetic;
      Alcotest.test_case "log(0.3) is a const arg"                       `Quick test_prior_arg_log_function;
      Alcotest.test_case "unit literal in a prior is converted"          `Quick test_prior_unit_literal_converted;
      Alcotest.test_case "priors with units are unit-invariant"          `Quick test_prior_unit_invariance;
      Alcotest.test_case "attack rate over a literal population"         `Quick test_attack_rate_literal_population;
      Alcotest.test_case "exp() and sqrt() as const args"                `Quick test_prior_arg_exp_and_sqrt;
    ];
    "prior_validation", [
      Alcotest.test_case "E230 non-const prior arg"                      `Quick test_e230_non_const_arg;
      Alcotest.test_case "E231 missing required kwarg"                   `Quick test_e231_missing_kwarg;
      Alcotest.test_case "E231 half_normal without sigma"                `Quick test_e231_missing_kwarg_half_normal;
      Alcotest.test_case "E233 unknown / extra kwarg"                    `Quick test_e233_unknown_kwarg;
      Alcotest.test_case "E233 typo'd kwarg ('mean' instead of 'mu')"    `Quick test_e233_typo_kwarg;
      Alcotest.test_case "E234 duplicate kwarg"                          `Quick test_e234_duplicate_kwarg;
      Alcotest.test_case "E235 uniform(lower>=upper)"                    `Quick test_e235_uniform_inverted;
      Alcotest.test_case "E235 beta(alpha<=0)"                           `Quick test_e235_beta_negative_alpha;
      Alcotest.test_case "E235 gamma(shape=0)"                           `Quick test_e235_gamma_zero_shape;
      Alcotest.test_case "E235 exponential(rate=0)"                      `Quick test_e235_exponential_zero_rate;
      Alcotest.test_case "E235 normal(sigma<0)"                          `Quick test_e235_normal_negative_sigma;
      Alcotest.test_case "E235 half_normal(sigma=0)"                     `Quick test_e235_half_normal_zero_sigma;
    ];
    "observation_projections", [
      Alcotest.test_case "sum(E) totals declared-stage strata"           `Quick test_prevalence_on_stratified_compartment;
      Alcotest.test_case "E[e1] picks single stratum"        `Quick test_prevalence_fully_indexed_stratified;
      Alcotest.test_case "bare I unstratified is unchanged"       `Quick test_prevalence_unstratified;
      Alcotest.test_case "E280: bare incidence(infection) on stratified model rejected" `Quick test_incidence_unindexed_cross_strata_is_rejected;
      Alcotest.test_case "E280: bare family on an indexed stream rejected (gh#677)" `Quick test_gh677_indexed_stream_bare_family_is_rejected;
      Alcotest.test_case "E280: partially indexed stream hint sums the rest (gh#677)" `Quick test_gh677_partially_indexed_stream_hint_sums_the_rest;
      Alcotest.test_case "E280's indexed-stream hint forms compile (gh#677)" `Quick test_gh677_hinted_forms_compile;
      Alcotest.test_case "E287: partial prevalence index caught at compile (gh#478/#494)" `Quick test_prevalence_partial_index_is_rejected_at_compile;
      Alcotest.test_case "the projection error names no mangled compartment (gh#494)" `Quick test_gh494_projection_error_does_not_name_a_mangled_compartment;
      Alcotest.test_case "the projection error is located at the index (gh#494)" `Quick test_gh494_projection_error_is_located_at_the_index;
      Alcotest.test_case "fully-indexed prevalence still compiles (gh#478)" `Quick test_prevalence_full_index_still_compiles;
      Alcotest.test_case "bare prevalence on unstratified still compiles (gh#478)" `Quick test_prevalence_bare_unstratified_still_compiles;
      Alcotest.test_case "indexed-stream prevalence still compiles (gh#478)" `Quick test_prevalence_indexed_stream_still_compiles;
      Alcotest.test_case "D1: prevalence(of, among) lowers as of / among" `Quick test_d1_prevalence_is_the_division;
      Alcotest.test_case "D2: numerator outside denominator is E357" `Quick test_d2_numerator_outside_denominator_is_e357;
      Alcotest.test_case "D2: pinned-level mismatch is E357" `Quick test_d2_pinned_level_mismatch_is_e357;
      Alcotest.test_case "D2: a cell-free denominator is not checked" `Quick test_d2_cell_free_denominator_is_not_checked;
      Alcotest.test_case "D5: E357 reports once per site with a row tally" `Quick test_d5_subset_reports_once_per_site;
      Alcotest.test_case "D3: mismatched collapse is E358" `Quick test_d3_mismatched_collapse_is_e358;
      Alcotest.test_case "D3: matched collapse compiles" `Quick test_d3_matched_collapse_compiles;
      Alcotest.test_case "D3: parallel sums over one axis compile" `Quick test_d3_parallel_sums_over_one_axis_compile;
      Alcotest.test_case "D3: collapse read through a let" `Quick test_d3_collapse_read_through_let;
      Alcotest.test_case "D4: a flow in of is E359" `Quick test_d4_flow_in_numerator_is_e359;
      Alcotest.test_case "D4: a flow through a let is E359" `Quick test_d4_flow_through_let_is_e359;
      Alcotest.test_case "D: a cyclic let reached from prevalence terminates" `Quick test_d_cyclic_let_terminates;
      Alcotest.test_case "D6: prevalence(X) is removed, migration inline" `Quick test_d6_single_argument_form_is_removed;
      Alcotest.test_case "D6: prevalence(X1, X2) is removed, migration inline" `Quick test_d6_multi_argument_form_is_removed;
      Alcotest.test_case "D6: the hint quotes the surface operand" `Quick test_d6_hint_quotes_the_surface_operand;
      Alcotest.test_case "D: a missing denominator is E250" `Quick test_d_missing_denominator_is_e250;
      Alcotest.test_case "D: an unknown argument is E251" `Quick test_d_unknown_argument_is_e251;
      Alcotest.test_case "D7: a proportion into a count slot is E304" `Quick test_d7_proportion_into_a_count_slot_is_e304;
      Alcotest.test_case "E: a bare stratified compartment is E280" `Quick test_e_bare_compartment_is_e280;
      Alcotest.test_case "E: a bare name inside a proportion is E280" `Quick test_e_bare_inside_a_proportion_is_e280;
      Alcotest.test_case "E: a bare name inside a binder sum is E280" `Quick test_e_bare_inside_a_binder_sum_is_e280;
      Alcotest.test_case "E: a let pooling by a bare name is E280 at the use" `Quick test_e_bare_pooling_let_is_e280;
      Alcotest.test_case "E: stated pooling compiles, sum(I) lowers as I did" `Quick test_e_stated_pooling_compiles_unchanged;
      Alcotest.test_case "E: the Total marker leaves no trace in the IR" `Quick test_e_total_marker_leaves_no_trace_in_the_ir;
      Alcotest.test_case "E: indexed-stream positive control (§10)" `Quick test_e_indexed_stream_positive_control;
      Alcotest.test_case "E: hand-rolled staging is a population stratum" `Quick test_e_hand_rolled_staging_is_a_population_stratum;
      Alcotest.test_case "E: via residence structure may be omitted" `Quick test_e_residence_structure_may_be_omitted;
      Alcotest.test_case "E: the hint's forms compile" `Quick test_e_hint_forms_compile;
      Alcotest.test_case "E: model dynamics untouched" `Quick test_e_dynamics_untouched;
      Alcotest.test_case "E: the let tag is per binding, not per use" `Quick test_e_let_tag_is_per_binding_not_per_use;
      Alcotest.test_case "E: the removed-prevalence hint states the pooling" `Quick test_e_removed_prevalence_hint_states_the_pooling;
      Alcotest.test_case "explicit sum(a in age, incidence(infection[a])) → flow sum" `Quick test_incidence_explicit_sum_compiles_to_flow_sum;
      Alcotest.test_case "B1a: incidence(a) + incidence(b) → flow sum" `Quick test_incidence_addition_lowers_to_flow_sum;
      Alcotest.test_case "B1a: sum(...) + incidence(...) flattens" `Quick test_incidence_addition_flattens_with_family_sum;
      Alcotest.test_case "B1a: a weighted incidence term is E341, not E100" `Quick test_weighted_incidence_is_named_not_e100;
      Alcotest.test_case "B1a: incidence mixed with state is E341" `Quick test_incidence_mixed_with_state_is_named;
      Alcotest.test_case "flow ratio: incidence(a) / (incidence(a) + incidence(b)) lowers to FlowRatio" `Quick test_flow_ratio_lowers;
      Alcotest.test_case "flow ratio: a ratio of different flows lowers (no subset rule)" `Quick test_flow_ratio_of_different_flows_lowers;
      Alcotest.test_case "flow ratio: stratified sides pool and index as a sum does" `Quick test_flow_ratio_stratified_sides_lower;
      Alcotest.test_case "flow ratio: carries its covers into the IR" `Quick test_flow_ratio_carries_its_covers;
      Alcotest.test_case "flow ratio: no covers is E350" `Quick test_flow_ratio_without_covers_is_e350;
      Alcotest.test_case "flow ratio: E348 never fires on a ratio stream" `Quick test_flow_ratio_never_meets_e348;
      Alcotest.test_case "flow ratio: a weighted side is still E341" `Quick test_flow_ratio_weighted_side_is_e341;
      Alcotest.test_case "flow ratio: a state side is still E341" `Quick test_flow_ratio_state_side_is_e341;
      Alcotest.test_case "flow ratio: a constant numerator is still E341" `Quick test_flow_ratio_constant_numerator_is_e341;
      Alcotest.test_case "flow ratio: subtraction in a side is still E341" `Quick test_flow_ratio_subtraction_in_a_side_is_e341;
      Alcotest.test_case "flow ratio: a second division is still E341" `Quick test_flow_ratio_second_division_is_e341;
      Alcotest.test_case "flow ratio: E341 names the ratio as an admitted shape" `Quick test_e341_names_the_ratio_form;
      Alcotest.test_case "flow ratio: a flow twice in one side is E342" `Quick test_flow_ratio_flow_twice_in_one_side_is_e342;
      Alcotest.test_case "flow ratio: an empty side after where is E351" `Quick test_flow_ratio_empty_side_is_e351;
      Alcotest.test_case "E352: a ratio of transition rates is refused" `Quick test_rate_ratio_is_e352;
      Alcotest.test_case "E352: names the window spelling" `Quick test_e352_names_the_window_spelling;
      Alcotest.test_case "E352: names the prevalence spelling" `Quick test_e352_names_the_instant_spelling;
      Alcotest.test_case "E352: names the transitions whose rates were divided" `Quick test_e352_names_the_transitions;
      Alcotest.test_case "E352: an import term beside the rates is named in the hint" `Quick test_rate_ratio_with_an_import_term_is_e352;
      Alcotest.test_case "E352: reaches a let-bound rate ratio" `Quick test_rate_ratio_through_a_let_is_e352;
      Alcotest.test_case "E352: prevalence(<rate ratio>) is the explicit instant form" `Quick test_prevalence_of_a_rate_ratio_is_the_explicit_instant_form;
      Alcotest.test_case "E352: a proportion of prevalences is not a rate ratio" `Quick test_prevalence_proportion_is_not_e352;
      Alcotest.test_case "flow ratio: dimensionless, so a count family refuses it (E304)" `Quick test_flow_ratio_is_refused_by_a_count_family;
      Alcotest.test_case "flow ratio: pairs with binomial, beta_binomial and bernoulli" `Quick test_flow_ratio_pairs_with_the_k_of_n_families;
      Alcotest.test_case "flow ratio: pairs with beta" `Quick test_flow_ratio_pairs_with_beta;
      Alcotest.test_case "flow bindings: Form 1 regularized beta_binomial + autodiff + roundtrip" `Quick test_flow_bindings_form1_regularized_beta_binomial;
      Alcotest.test_case "flow bindings: Form 2 omitted projected + direct flow_grad" `Quick test_flow_bindings_form2_omitted_projected;
      Alcotest.test_case "flow bindings: indexed let inc[a in age] weighted sum" `Quick test_flow_bindings_indexed_weighted_sum;
      Alcotest.test_case "flow bindings: E350/E341/E342/E122/E283/n-flow/missing-projected rejections" `Quick test_flow_bindings_rejections;
      Alcotest.test_case "gh#678: binder collision in a flow union is E342" `Quick test_flow_union_rejects_binder_collision;
      Alcotest.test_case "gh#678: named-index collision is E342" `Quick test_flow_union_rejects_named_index_collision;
      Alcotest.test_case "gh#678: distinct flows in one stratum still compile" `Quick test_flow_union_allows_distinct_flows_same_stratum;
      Alcotest.test_case "incidence(infection[child]) picks one stratum" `Quick test_incidence_positional_indexed_pins_one_stratum;
      Alcotest.test_case "gh#669: incidence(a, b) is rejected, not silently truncated" `Quick test_gh669_incidence_several_flows_is_rejected;
      Alcotest.test_case "gh#669: the diagnostic names every flow given" `Quick test_gh669_incidence_several_flows_names_every_flow;
      Alcotest.test_case "gh#669: the diagnostic points at the projection" `Quick test_gh669_incidence_several_flows_is_located_at_the_projection;
      Alcotest.test_case "gh#669: the hint names a form that compiles" `Quick test_gh669_incidence_several_flows_hint_names_a_working_form;
      Alcotest.test_case "gh#669: incidence() with no transition is rejected" `Quick test_gh669_incidence_with_no_argument_is_rejected;
      Alcotest.test_case "gh#669: incidence() rejects a keyword argument" `Quick test_gh669_incidence_keyword_argument_is_rejected;
      Alcotest.test_case "gh#669: no diagnostic names the '?' sentinel" `Quick test_gh669_no_argument_diagnostic_does_not_name_the_sentinel;
      Alcotest.test_case "gh#669: bare incidence on a family reaches E280" `Quick test_gh669_bare_incidence_on_family_reaches_the_aggregation_rule;
      Alcotest.test_case "nested sum over 2 dims → flow sum (E280 pooled form)" `Quick test_incidence_nested_sum_over_two_dims_compiles_to_flow_sum;
      Alcotest.test_case "aggregation sum honours its where guard" `Quick test_incidence_sum_honours_where_guard;
      Alcotest.test_case "E263: unknown dimension in a reduction (gh#488)" `Quick test_unknown_dimension_in_sum_is_rejected;
      Alcotest.test_case "E263 on a reduction is located at the binder" `Quick test_unknown_dimension_in_sum_is_located;
      Alcotest.test_case "one typo, one E263 (A2 replaces the stride-site one)" `Quick test_unknown_reduction_dim_reports_once;
      Alcotest.test_case "A6: E263 for a DECLARATION binder's undeclared axis" `Quick test_a6_undeclared_binder_dim_is_rejected;
      Alcotest.test_case "A6: no mangled `S_a` / `I_a` survives" `Quick test_a6_no_mangled_name_survives;
      Alcotest.test_case "A6: the silently-unstratified family is rejected" `Quick test_a6_silently_unstratified_family_is_rejected;
      Alcotest.test_case "A6: the check covers non-transition binders too" `Quick test_a6_covers_other_index_binders;
      Alcotest.test_case "A6: a declared axis still expands (negative control)" `Quick test_a6_declared_dimension_still_compiles;
      Alcotest.test_case "E263: unknown dimension in a PROJECTION sum (gh#488)" `Quick test_unknown_dimension_in_projection_sum_is_rejected;
      Alcotest.test_case "declared axis in a projection sum still lowers to the flow sum" `Quick test_declared_dimension_in_projection_sum_compiles;
      Alcotest.test_case "a where guard that empties the domain still compiles" `Quick test_empty_guard_domain_still_compiles;
      Alcotest.test_case "E[child] on staged+stratified E pools that stratum's stages (gh#478)" `Quick test_prevalence_indexed_cell_on_staged_stratified_compartment;
      Alcotest.test_case "bare I on hyper_erlang pools branch stages (gh#487)" `Quick test_prevalence_bare_on_hyper_erlang_pools_branch_stages;
      Alcotest.test_case "projected = Y1 + Y2 resolves as an expression" `Quick test_prevalence_arithmetic_argument_resolves_as_expression;
      Alcotest.test_case "incidence(infection[age=adult]) named index"   `Quick test_incidence_named_indexed_pins_one_stratum;
      Alcotest.test_case "incidence(infection) unstratified unchanged"   `Quick test_incidence_unstratified;
      Alcotest.test_case "let-bound projected inlines (not E507)"        `Quick test_let_bound_projection_inlines;
    ];
    "likelihood_kwargs", [
      Alcotest.test_case "poisson(rate = projected) parses"              `Quick test_poisson_rate_kwarg_parses;
      Alcotest.test_case "E250 positional arg in likelihood"             `Quick test_poisson_positional_errors;
      Alcotest.test_case "E251 unknown kwarg in likelihood"              `Quick test_likelihood_unknown_kwarg_errors;
    ];
    "survey_denominators", [
      Alcotest.test_case "binomial(n = tested) → ObsColumnRef leaf"       `Quick test_survey_denominator_resolves_to_obs_column_ref;
      Alcotest.test_case "E277: declared-but-unreferenced aux column is dead" `Quick test_unreferenced_aux_column_is_dead;
    ];
    "unchecked_dim_escape", [
      Alcotest.test_case "parses with all three kwargs"               `Quick test_unchecked_dim_parses;
      Alcotest.test_case "missing `reason` → E240"                    `Quick test_unchecked_dim_requires_reason;
      Alcotest.test_case "unknown dim name → E240"                    `Quick test_unchecked_dim_unknown_dim_name;
      Alcotest.test_case "He 2010-style (I+ι)^α rate typechecks"      `Quick test_unchecked_dim_he_style_typechecks;
    ];
    "forcing_unit_annotations", [
      Alcotest.test_case "'per_day → dim (0,-1)"                     `Quick test_sinusoidal_per_day_dim;
      Alcotest.test_case "'ratio → dim (0,0)"                        `Quick test_sinusoidal_ratio_dim;
      Alcotest.test_case "'count → dim (1,0)"                        `Quick test_sinusoidal_count_dim;
      Alcotest.test_case "gh#308 interpolated ISO-date time_col → day-offsets" `Quick test_interpolated_iso_date_time_col;
      Alcotest.test_case "gh#308 interpolated numeric time_col passes through"  `Quick test_interpolated_numeric_time_col;
      Alcotest.test_case "gh#308 interpolated ISO-date time_col w/o origin errors (E209)" `Quick test_interpolated_iso_date_no_origin_errors;
      Alcotest.test_case "forcing without unit literal is an error" `Quick test_forcing_without_unit_errors;
      Alcotest.test_case "comma in scenario set{} block hints newline separator" `Quick test_scenario_set_comma_separator_hint;
    ];
    "derived_expr_projections", [
      Alcotest.test_case "`projected = I_m + I_s` emits DerivedExpr"    `Quick test_projected_bare_sum_emits_derived_expr;
      Alcotest.test_case "`projected = (I_m + I_s) / N` compiles"       `Quick test_projected_proportion_compiles;
    ];
    "hierarchical_priors", [
      Alcotest.test_case "parses `alpha[age] ~ log_normal(mu=mu_h, sigma=s_h) | age`" `Quick test_hierarchical_prior_parses;
      Alcotest.test_case "scalar leaf populates Ir.(Ir.param_hierarchical parameter)"          `Quick test_hierarchical_scalar_leaf_ir_shape;
      Alcotest.test_case "indexed leaf expands per dim with shared hyperparents"     `Quick test_hierarchical_indexed_ir_shape;
      Alcotest.test_case "C1: self-reference rejected (E236)"                        `Quick test_hierarchical_self_reference_rejected;
      Alcotest.test_case "C2: cycle rejected (E236)"                                 `Quick test_hierarchical_cycle_rejected;
      Alcotest.test_case "C3: 3-level chain compiles cleanly"                        `Quick test_hierarchical_three_level_chain_compiles;
    ];
    "branching_destinations", [
      Alcotest.test_case "parser accepts `X --> {Y:p, Z:1-p}`"         `Quick test_branching_parses;
      Alcotest.test_case "desugars to two weight-scaled transitions"    `Quick test_branching_equivalent_to_two_transitions;
      Alcotest.test_case "indexed `[a in age]` expands per age × branch" `Quick test_branching_indexed_by_age;
      Alcotest.test_case "gh#1205: constant weights over 1 → E423"      `Quick test_branch_weights_over_one_rejected;
      Alcotest.test_case "gh#1205: constant weights under 1 → E423"     `Quick test_branch_weights_under_one_rejected;
      Alcotest.test_case "gh#1205: let-constant weight checked"         `Quick test_branch_weights_let_constant_rejected;
      Alcotest.test_case "gh#1205: constant weights summing to 1"       `Quick test_branch_weights_sum_to_one_ok;
      Alcotest.test_case "gh#1205: within tolerance accepted"           `Quick test_branch_weights_within_tolerance_ok;
      Alcotest.test_case "gh#1205: outside tolerance rejected"          `Quick test_branch_weights_outside_tolerance_rejected;
      Alcotest.test_case "gh#1205: parameterised weights accepted"      `Quick test_branch_weights_parameterised_ok;
      Alcotest.test_case "gh#1205: unit/function/let constants checked" `Quick test_branch_weights_other_constant_spellings_rejected;
      Alcotest.test_case "gh#1205: unit/function constants summing to 1" `Quick test_branch_weights_other_constant_spellings_ok;
      Alcotest.test_case "gh#1205: constant weight outside [0,1]"       `Quick test_branch_weights_out_of_range_rejected;
      Alcotest.test_case "gh#1205: out of range beside a parameter"     `Quick test_branch_weights_out_of_range_beside_param_rejected;
      Alcotest.test_case "gh#1205: non-finite constant weight"          `Quick test_branch_weights_non_finite_rejected;
      Alcotest.test_case "gh#1205: weights 1 and 0 accepted"            `Quick test_branch_weights_boundary_ok;
    ];
    "multi_source_transitions", [
      Alcotest.test_case "parser accepts `S + I --> I + I`"              `Quick test_multi_source_parses;
      Alcotest.test_case "catalyst collapse preserves single-source IR"  `Quick test_multi_source_catalyst_collapses;
      Alcotest.test_case "bimolecular A + B --> C → {A:-1, B:-1, C:+1}"  `Quick test_multi_source_bimolecular_stoich;
      Alcotest.test_case "indexed `bite[a in age]` expands per age"      `Quick test_multi_source_indexed_by_age;
    ];
    "diagnostic_test_likelihood", [
      Alcotest.test_case "parses + rewrites p to sens·π + (1−spec)·(1−π)" `Quick test_diagnostic_test_parses;
      Alcotest.test_case "IR equivalent to hand-inlined correction"        `Quick test_diagnostic_test_equivalence;
      Alcotest.test_case "bernoulli base supported"                        `Quick test_diagnostic_test_bernoulli;
      Alcotest.test_case "E253 rejects unsupported base (poisson)"        `Quick test_diagnostic_test_bad_base;
      Alcotest.test_case "E254 rejects missing kwargs"                    `Quick test_diagnostic_test_missing_kwargs;
      Alcotest.test_case "gh#1323: E379 constant sens/spec outside [0,1]" `Quick test_diagnostic_test_accuracy_out_of_range_rejected;
      Alcotest.test_case "gh#1323: E379 non-finite constant sens/spec"    `Quick test_diagnostic_test_accuracy_non_finite_rejected;
      Alcotest.test_case "gh#1323: sens/spec in [0,1] accepted"           `Quick test_diagnostic_test_accuracy_in_range_ok;
      Alcotest.test_case "gh#1328: E379 constant probability arguments"   `Quick test_probability_args_out_of_range_rejected;
      Alcotest.test_case "gh#1338: E379 beta mean excludes 0 and 1"        `Quick test_beta_mean_open_interval;
      Alcotest.test_case "gh#1328: E379 diagnostic_test base p as written" `Quick test_diagnostic_test_base_p_checked_as_written;
      Alcotest.test_case "gh#1328: E379 diagnostic_test sens reported once" `Quick test_diagnostic_test_sens_reported_once;
      Alcotest.test_case "gh#1328: E379 init-law probabilities"           `Quick test_init_law_probability_rejected;
      Alcotest.test_case "gh#1328: probability arguments in [0,1] accepted" `Quick test_probability_args_in_range_ok;
    ];
    "lineage_individual_sampling", [
      Alcotest.test_case "#[lineage] parses (both forms) → identical IR"   `Quick test_lineage_parses_both_forms;
      Alcotest.test_case "accepts β·S·I/N (freq-dependent)"               `Quick test_lineage_accepts_freq_dependent;
      Alcotest.test_case "accepts multi-pool β·S·(β_I·I+β_A·A)/N"         `Quick test_lineage_accepts_multi_pool;
      Alcotest.test_case "accepts stratified contact-matrix rate"          `Quick test_lineage_accepts_stratified;
      Alcotest.test_case "E601 rejects β·S·(I+ι)^α/N at nonlinear subterm" `Quick test_lineage_rejects_nonlinear_e601;
      Alcotest.test_case "E601 rejects a product of parents (gh#1204)"      `Quick test_lineage_rejects_product_of_parents_e601;
      Alcotest.test_case "a product with one parent factor is accepted"   `Quick test_lineage_product_with_one_parent_still_accepted;
      Alcotest.test_case "weight(I) = β·S/N for freq-dependent"            `Quick test_lineage_weight_freq_dependent;
      Alcotest.test_case "multi-pool weights β·β_I·S/N, β·β_A·S/N"         `Quick test_lineage_weight_multi_pool;
      Alcotest.test_case "a parent-free if is linear (gh#1276)"            `Quick test_lineage_parent_free_if_is_linear;
      Alcotest.test_case "an if reading a parent is E601 (gh#1276)"        `Quick test_lineage_if_reading_a_parent_is_e601;
      Alcotest.test_case "identity subgraph SEIR S→E tracks {E,I,R}"       `Quick test_lineage_identity_subgraph_seir;
      Alcotest.test_case "identity subgraph SIRS cycle tracks {S,I,R}"     `Quick test_lineage_identity_subgraph_sirs_cycle;
      Alcotest.test_case "inert when no #[lineage] annotations"            `Quick test_lineage_inert_when_absent;
      Alcotest.test_case "E110 unknown attribute #[transmission]"          `Quick test_lineage_unknown_attribute_e110;
    ];
    "calendar_time", [
      Alcotest.test_case "origin → string + numeric origin_rata_die"        `Quick test_origin_rata_die_emitted;
      Alcotest.test_case "no origin → no origin_rata_die"                   `Quick test_origin_absent_no_rata_die;
    ];
    "time_positions", [
      Alcotest.test_case "census: every position in the scratch models is lowered"
        `Quick test_time_census_coverage_scratch;
      Alcotest.test_case "census: every position in the golden models is lowered"
        `Quick test_time_census_coverage_goldens;
      Alcotest.test_case "the context's declarations hold every expression site"
        `Quick test_current_declarations_hold_every_site;
    ];
    "typed_time_phase1", [
      (* Positive cases — must compile without error. *)
      Alcotest.test_case "5 'months table value (unanchored) is legal"
        `Quick test_typed_time_pos_5months_table_value;
      Alcotest.test_case "0.087 'per_month rate in anchored mode is legal"
        `Quick test_typed_time_pos_per_month_rate_in_anchored;
      Alcotest.test_case "simulate.to = 600 'months refused, hint names add_calendar_months (anchored)"
        `Quick test_typed_time_pos_simulate_to_months_oneshot;
      Alcotest.test_case "duration param bounds with 'months stay Exact"
        `Quick test_typed_time_pos_duration_param_bounds_with_months;
      Alcotest.test_case "unanchored 'months axis (dacca shape) compiles"
        `Quick test_typed_time_pos_unanchored_months_axis;
      (* Rule 1 (E321): Instant + CalendarDuration. *)
      Alcotest.test_case "E321 date(...) + 6 'months rejected"
        `Quick test_typed_time_e321_date_plus_months_rejected;
      Alcotest.test_case "E321 laundered through let: date(...) + d where d = 6 'months"
        `Quick test_typed_time_e321_laundered_through_let;
      Alcotest.test_case "E321 hint mentions add_calendar_months + 'days fallback"
        `Quick test_typed_time_e321_hint_text;
      Alcotest.test_case "E321 hint span follows the literal's unit (gh#843)"
        `Quick test_typed_time_e321_hint_span_matches_unit;
      Alcotest.test_case "E321 hint span follows the literal's count (gh#843)"
        `Quick test_typed_time_e321_hint_span_matches_count;
      Alcotest.test_case "E321 hint names the primitive for the unit (gh#843)"
        `Quick test_typed_time_e321_hint_exact_fn_matches_unit;
      Alcotest.test_case "E321 hint span folds through a let binding (gh#843)"
        `Quick test_typed_time_e321_hint_span_through_let;
      Alcotest.test_case "E321 hint invents no span for a non-constant (gh#843)"
        `Quick test_typed_time_e321_hint_no_span_when_not_constant;
      (* E360: arithmetic with no meaning on an instant (gh#1070). *)
      Alcotest.test_case "E360 Instant + Instant rejected (gh#1070)"
        `Quick test_e360_instant_plus_instant;
      Alcotest.test_case "E360 k * Instant rejected (gh#1070)"
        `Quick test_e360_scalar_times_instant;
      Alcotest.test_case "E360 Duration - Instant rejected (gh#1070)"
        `Quick test_e360_duration_minus_instant;
      Alcotest.test_case "E360 Instant + bare number rejected (gh#1070)"
        `Quick test_e360_instant_plus_bare_number;
      Alcotest.test_case "E360 Instant + Instant through a let rejected (gh#1070)"
        `Quick test_e360_instant_plus_instant_through_let;
      Alcotest.test_case "Instant - Instant is a duration, still legal (gh#1070)"
        `Quick test_e360_instant_minus_instant_allowed;
      Alcotest.test_case "k * (t0 - t) in a rate is not refused (gh#1070)"
        `Quick test_e360_scaled_offset_from_model_time_allowed;
      Alcotest.test_case "E360 unitless constant expression offset (gh#1070)"
        `Quick test_e360_unitless_constant_expression_offset;
      Alcotest.test_case "E360 sum of instants (gh#1070)"
        `Quick test_e360_sum_of_instants;
      Alcotest.test_case "E360 one diagnostic per malformed term (gh#1070)"
        `Quick test_e360_one_diagnostic_per_malformed_term;
      Alcotest.test_case "gh#1096 value_at's time argument is time-typed"
        `Quick test_gh1096_value_at_time_is_typed;
      Alcotest.test_case "gh#1096 a conditional may not mix instant and duration"
        `Quick test_gh1096_conditional_mixes_instant_and_duration;
      (* Rule 2 (E320): time_unit = 'months/'years with origin. *)
      Alcotest.test_case "E320 time_unit = 'months with origin rejected"
        `Quick test_typed_time_e320_time_unit_months_with_origin_rejected;
      Alcotest.test_case "E320 hint mentions 'days switch + silent-shift trap"
        `Quick test_typed_time_e320_hint_text;
      (* Rule 7 (E322): calendar cadence in recurring schedule. *)
      Alcotest.test_case "E322 every = 1 'months in anchored recurring rejected"
        `Quick test_typed_time_e322_calendar_cadence_in_recurring;
      Alcotest.test_case "E322 unanchored every = 1 'months is fine (vacuous rule)"
        `Quick test_typed_time_e322_unanchored_months_cadence_ok;
      Alcotest.test_case "gh#1088 E322 calendar output cadence under origin rejected"
        `Quick test_gh1088_calendar_output_cadence_rejected;
      Alcotest.test_case "gh#1088 fixed output cadence, or unanchored, still compiles"
        `Quick test_gh1088_exact_output_cadence_ok;
      Alcotest.test_case "gh#1120 E322 calendar at_day under origin rejected"
        `Quick test_gh1120_calendar_at_day_rejected;
      Alcotest.test_case "gh#1120 fixed at_day, or unanchored, still compiles"
        `Quick test_gh1120_exact_at_day_ok;
      Alcotest.test_case "gh#1069 E321 calendar width in any covers form rejected"
        `Quick test_gh1069_calendar_covers_width_rejected;
      Alcotest.test_case "gh#1069 fixed covers width, or unanchored, still compiles"
        `Quick test_gh1069_exact_covers_width_ok;
      (* Rule 4 (E323): bare-numeric on=[] in anchored periodic. *)
      Alcotest.test_case "E323 bare-numeric on=[7:100] in anchored periodic rejected"
        `Quick test_typed_time_e323_bare_numeric_on_periodic_anchored;
      Alcotest.test_case "gh#1135 E406 reversed periodic on range rejected"
        `Quick test_gh1135_periodic_on_reversed_range_rejected;
      Alcotest.test_case "gh#1135 one-bin periodic on range still compiles"
        `Quick test_gh1135_periodic_on_single_bin_range_ok;
      Alcotest.test_case "gh#1139 E406 periodic on range wholly past the period"
        `Quick test_gh1139_periodic_on_range_wholly_past_period_rejected;
      Alcotest.test_case "gh#1139 E406 periodic on range partly past the period"
        `Quick test_gh1139_periodic_on_range_partly_past_period_rejected;
      Alcotest.test_case "gh#1139 periodic on range ending at the last bin compiles"
        `Quick test_gh1139_periodic_on_range_ending_at_last_bin_ok;
      Alcotest.test_case "gh#1148 weekly periodic on range switches on its bin"
        `Quick test_gh1148_weekly_range_switches_on_its_bin;
      Alcotest.test_case "gh#1148 weekly periodic multi-bin aligned ranges"
        `Quick test_gh1148_weekly_multi_bin_ranges;
      Alcotest.test_case "gh#1148 unitless periodic on endpoints are model time"
        `Quick test_gh1148_unitless_endpoints_are_model_time;
      Alcotest.test_case "gh#1148 E406 periodic on range off a bin start"
        `Quick test_gh1148_misaligned_start_rejected;
      Alcotest.test_case "gh#1148 E406 periodic on range off a bin end"
        `Quick test_gh1148_misaligned_end_rejected;
      Alcotest.test_case "gh#1148 E406 past-period bound is the last bin end"
        `Quick test_gh1148_past_period_bound_is_last_bin_end;
      Alcotest.test_case "gh#1148 E406 past-period bound with a fractional period"
        `Quick test_gh1148_past_period_bound_fractional_period;
      Alcotest.test_case "I401 periodic period not a whole number of steps"
        `Quick test_i401_periodic_fractional_bins_noted;
      Alcotest.test_case "I401 silent when the period is whole steps"
        `Quick test_i401_periodic_whole_bins_silent;
      (* Rule 5 (W324, W325): bare-numeric in time positions. *)
      Alcotest.test_case "W324 bare-numeric simulate.from/to warns under origin"
        `Quick test_typed_time_w324_bare_numeric_simulate_warning;
      Alcotest.test_case "W324 not fired when simulate fields are unit-annotated"
        `Quick test_typed_time_w324_unit_annotated_simulate_no_warning;
      Alcotest.test_case "W325 bare-numeric at-schedule warns under origin"
        `Quick test_typed_time_w325_bare_numeric_at_schedule_warning;
      (* gh#134: symmetric negatives + events-block coverage for the
         model-side calendar nudge (sibling of data-loader W326). *)
      Alcotest.test_case "gh134 date() simulate.from/to does not warn W324"
        `Quick test_gh134_date_simulate_from_to_no_w324;
      Alcotest.test_case "gh134 date() intervention at[..] does not warn W325"
        `Quick test_gh134_date_intervention_at_no_w325;
      Alcotest.test_case "gh134 bare-numeric events at[..] warns W325"
        `Quick test_gh134_events_bare_numeric_at_warns_w325;
      Alcotest.test_case "gh134 unanchored bare-numeric does not warn W324/W325"
        `Quick test_gh134_unanchored_bare_numeric_no_nudge;
    ];
    "typed_time_phase2", [
      (* add_calendar_months / add_calendar_years: canonical cases (§8) *)
      Alcotest.test_case "Jan 31 + 1 month → Feb 29 (leap)"
        `Quick test_phase2_add_months_leap_feb_clamp;
      Alcotest.test_case "Jan 31 + 1 month → Feb 28 (non-leap)"
        `Quick test_phase2_add_months_non_leap_feb_clamp;
      Alcotest.test_case "Feb 29 + 1 year → Feb 28 (leap → non-leap clamp)"
        `Quick test_phase2_add_years_leap_to_non_leap;
      Alcotest.test_case "Jan 31 + 13 months → Feb 28 (cross year-end)"
        `Quick test_phase2_add_months_13_crosses_year;
      Alcotest.test_case "Mar 31 + 1 month → Apr 30"
        `Quick test_phase2_add_months_mar_to_apr;
      Alcotest.test_case "Mar 31 − 1 month → Feb 29 (leap)"
        `Quick test_phase2_sub_months_mar_to_feb_leap;
      Alcotest.test_case "Mar 31 − 1 month → Feb 28 (non-leap)"
        `Quick test_phase2_sub_months_mar_to_feb_non_leap;
      Alcotest.test_case "add_calendar_months(origin, 6) resolves in anchored model"
        `Quick test_phase2_add_months_origin_anchored;
      Alcotest.test_case "E327 add_calendar_months in unanchored model"
        `Quick test_phase2_add_months_unanchored_errors;
      (* date_range *)
      Alcotest.test_case "date_range affine start–end produces 53 weekly entries"
        `Quick test_phase2_date_range_affine_start_end;
      Alcotest.test_case "date_range affine count = 24 produces 25 entries"
        `Quick test_phase2_date_range_affine_count;
      Alcotest.test_case "date_range calendar_months = 3 over 5 years produces 21 entries"
        `Quick test_phase2_date_range_calendar_months_start_end;
      Alcotest.test_case "date_range calendar_years = 1 count = 5 produces 6 entries"
        `Quick test_phase2_date_range_calendar_years_count;
      Alcotest.test_case "gh#1068 date_range count form from Jan 31 equals add_calendar_months(start, i)"
        `Quick test_gh1068_date_range_month_end_count;
      Alcotest.test_case "gh#1068 date_range start-end form from Jan 31 equals add_calendar_months(start, i)"
        `Quick test_gh1068_date_range_month_end_start_end;
      Alcotest.test_case "gh#1068 date_range calendar_years from Feb 29 equals add_calendar_years(start, i)"
        `Quick test_gh1068_date_range_leap_day_calendar_years;
      Alcotest.test_case "W328 non-aligned end fires with inclusive_end hint"
        `Quick test_phase2_date_range_non_aligned_end_w328;
      Alcotest.test_case "gh#1100 inclusive_end = false drops an on-cadence end (every)"
        `Quick test_gh1100_exclusive_end_fixed_day;
      Alcotest.test_case "gh#1100 inclusive_end = false drops an on-cadence end (calendar)"
        `Quick test_gh1100_exclusive_end_calendar;
      Alcotest.test_case "gh#1100 inclusive_end = false with end = start is empty"
        `Quick test_gh1100_exclusive_end_equal_to_start;
      Alcotest.test_case "gh#1093 date_range pinned against an offset-from-start spec"
        `Quick test_gh1093_date_range_pinned_grid;
      Alcotest.test_case "gh#1093 ymd_of_days inverts days_of_date over 1600-2600"
        `Quick test_gh1093_ymd_of_days_inverts_days_of_date;
      Alcotest.test_case "E329 every = 0 rejected as non-positive"
        `Quick test_phase2_date_range_zero_cadence_errors;
      Alcotest.test_case "E329 calendar_months = -1 rejected as non-positive"
        `Quick test_phase2_date_range_negative_calendar_cadence_errors;
      Alcotest.test_case "E329 count = 0 rejected"
        `Quick test_phase2_date_range_count_zero_errors;
      Alcotest.test_case "gh#1118 E329 end before start rejected (every)"
        `Quick test_gh1118_date_range_end_before_start_affine;
      Alcotest.test_case "gh#1118 E329 end before start rejected (every, exclusive)"
        `Quick test_gh1118_date_range_end_before_start_affine_exclusive;
      Alcotest.test_case "gh#1118 E329 end before start rejected (calendar_months)"
        `Quick test_gh1118_date_range_end_before_start_calendar;
      Alcotest.test_case "gh#1118 end = start still gives [start]"
        `Quick test_gh1118_date_range_end_equals_start_ok;
      Alcotest.test_case "E327 calendar cadence in unanchored model"
        `Quick test_phase2_date_range_calendar_in_unanchored_errors;
      Alcotest.test_case "gh#1123 E220 date() start + every + count in unanchored model"
        `Quick test_gh1123_date_range_date_start_every_count_unanchored_e220;
      Alcotest.test_case "gh#1123 E220 date() start + every + end in unanchored model"
        `Quick test_gh1123_date_range_date_start_every_end_unanchored_e220;
      Alcotest.test_case "gh#1123 E327 add_calendar_months start + every in unanchored model"
        `Quick test_gh1123_date_range_add_calendar_start_unanchored_e327;
      (* Round-trip W327 *)
      Alcotest.test_case "W327 round-trip composition warns on month-end clamp"
        `Quick test_phase2_round_trip_w327;
      (* origin *)
      Alcotest.test_case "origin in simulate.from resolves to 0 (anchored)"
        `Quick test_phase2_origin_in_simulate_from_anchored;
      Alcotest.test_case "E327 origin reference in unanchored model"
        `Quick test_phase2_origin_in_unanchored_errors;
    ];
    "simulate_dt", [
      Alcotest.test_case "dt = 0.5 lowers to simulation.dt = Some 0.5"
        `Quick test_simulate_dt_plain;
      Alcotest.test_case "no dt → simulation.dt = None"
        `Quick test_simulate_dt_omitted_is_none;
      Alcotest.test_case "dt = 0.05 'months is unit-aware (→ days)"
        `Quick test_simulate_dt_unit_aware;
      Alcotest.test_case "E106 unknown simulate key (typo) errors"
        `Quick test_simulate_unknown_key_errors;
    ];
    "unit_literals", [
      Alcotest.test_case "E102 typo'd unit 'per_capita is a diagnostic, not a lex error"
        `Quick test_unknown_unit_literal_e102;
      Alcotest.test_case "known unit 'per_day still lexes and compiles"
        `Quick test_known_unit_literal_still_ok;
    ];
    "time_unit_validation", [
      Alcotest.test_case "E228 time_unit = 'per_day (rate unit)"  `Quick test_time_unit_rate_rejected;
      Alcotest.test_case "E228 time_unit = 'count"                `Quick test_time_unit_count_rejected;
      Alcotest.test_case "E228 time_unit = 'ratio"                `Quick test_time_unit_ratio_rejected;
      Alcotest.test_case "duration time_units still compile"      `Quick test_time_unit_durations_still_compile;
      Alcotest.test_case "E228 fires instead of the E001 days_per fallout"
        `Quick test_time_unit_bad_reported_before_e001;
    ];
    "forcing_kwargs", [
      Alcotest.test_case "E409 unknown forcing kwarg (value_column typo) errors"
        `Quick test_forcing_unknown_kwarg_e409;
      Alcotest.test_case "known forcing kwargs still compile"
        `Quick test_forcing_known_kwargs_ok;
    ];
    "bspline_forcing", [
      Alcotest.test_case "uniform window compiles" `Quick test_bspline_uniform_compiles;
      Alcotest.test_case "explicit breakpoints compile" `Quick test_bspline_explicit_compiles;
      Alcotest.test_case "last_obs window end is an obs_anchor" `Quick test_bspline_anchored_window;
      Alcotest.test_case "log link adds ln s to each coefficient" `Quick test_bspline_log_link_shifts_coefficients;
      Alcotest.test_case "E408 both knot forms" `Quick test_bspline_both_knot_forms_e408;
      Alcotest.test_case "E408 no knots" `Quick test_bspline_no_knots_e408;
      Alcotest.test_case "E408 window not [a, b]" `Quick test_bspline_window_shape_e408;
      Alcotest.test_case "E408 n_basis with breakpoints" `Quick test_bspline_n_basis_with_breakpoints_e408;
      Alcotest.test_case "E408 coefficient count" `Quick test_bspline_coef_count_e408;
      Alcotest.test_case "E408 n_basis <= degree" `Quick test_bspline_n_basis_not_above_degree_e408;
      Alcotest.test_case "E408 degree above 5, both spline kinds" `Quick test_spline_degree_above_five_e408;
      Alcotest.test_case "E409 unknown bspline key" `Quick test_bspline_unknown_key_e409;
      Alcotest.test_case "E411 unknown link" `Quick test_spline_unknown_link_e411;
      Alcotest.test_case "∂f/∂c is its basis function (both kinds, both links)" `Quick test_spline_coef_gradient_is_its_basis;
      Alcotest.test_case "coefficient arithmetic gets the chain rule" `Quick test_spline_coef_gradient_chain_rule;
      Alcotest.test_case "E600 parameter in a window or period" `Quick test_spline_structural_parameter_still_e600;
      Alcotest.test_case "parameter coefficient compiles with a gradient" `Quick test_bspline_param_coef_compiles_with_gradient;
      Alcotest.test_case "E301 dimensioned log-link coefficient" `Quick test_bspline_log_link_dimensioned_coef_e301;
      Alcotest.test_case "smooth compiles to its cells and per" `Quick test_smooth_compiles;
      Alcotest.test_case "smooth gradients read the linear and whitened bases" `Quick test_smooth_gradient_spaces;
      Alcotest.test_case "smooth refusals (E413, E414)" `Quick test_smooth_refusals;
      Alcotest.test_case "E600 parameter in smooth per" `Quick test_smooth_param_per_is_e600;
      Alcotest.test_case "E301 smooth dimensions" `Quick test_smooth_dimensions_e301;
    ];
    "forcing_typed_args_gh423", [
      Alcotest.test_case "method = linear (bare, valid) compiles"
        `Quick test_forcing_method_bare_linear_ok;
      Alcotest.test_case "method = \"linear\" (quoted) → E411 bare-enum migration"
        `Quick test_forcing_method_quoted_e411;
      Alcotest.test_case "method = banana (unknown value) → E411"
        `Quick test_forcing_method_unknown_e411;
      Alcotest.test_case "quoted file-column selectors compile"
        `Quick test_forcing_selector_quoted_ok;
      Alcotest.test_case "bare value_col = force → E410 quote-the-column"
        `Quick test_forcing_selector_bare_e410;
    ];
    "schedule_until_to_gh423", [
      Alcotest.test_case "recurring `to = ` window end compiles"
        `Quick test_schedule_to_recurring_ok;
      Alcotest.test_case "recurring `until = ` → E113 until→to migration"
        `Quick test_schedule_until_migration_e113;
    ];
    "block_separators", [
      Alcotest.test_case "comma between `parameters` members → directional E001"
        `Quick test_sep_comma_in_parameters;
      Alcotest.test_case "comma between `transitions` members → directional E001"
        `Quick test_sep_comma_in_transitions;
      Alcotest.test_case "comma between `dimensions` members → directional E001"
        `Quick test_sep_comma_in_dimensions;
      Alcotest.test_case "missing comma between `compartments` members → directional E001"
        `Quick test_sep_missing_comma_in_compartments;
      Alcotest.test_case "canonical separators still compile (golden-neutral)"
        `Quick test_sep_canonical_separators_compile;
    ];
    "projection_indexed_let_f36", [
      Alcotest.test_case "indexed let-family projection compiles (count family)"
        `Quick test_projection_indexed_let_count_ok;
      Alcotest.test_case "indexed let-family projection compiles (proportion family)"
        `Quick test_projection_indexed_let_prop_ok;
    ];
    "covers_gh833", [
      Alcotest.test_case "gh#1206 unknown projection key → E121" `Quick test_obs_unknown_projection_key_is_e121;
      Alcotest.test_case "gh#1206 misspelled projected, located" `Quick test_obs_misspelled_projected_is_e121_located;
      Alcotest.test_case "gh#1206 second projected → E122"       `Quick test_obs_duplicate_projected_is_e122;
      Alcotest.test_case "gh#1206 second emit_schedule → E122"   `Quick test_obs_duplicate_emit_schedule_is_e122;
      Alcotest.test_case "gh#1206 projected key compiles"        `Quick test_obs_projected_key_compiles;
      Alcotest.test_case "gh#1206 second columns → E122"         `Quick test_obs_duplicate_columns_is_e122;
      Alcotest.test_case "gh#1206 second covers → E122"          `Quick test_obs_duplicate_covers_is_e122;
      Alcotest.test_case "gh#1206 second `~` line → E122"        `Quick test_obs_duplicate_measurement_is_e122;
      Alcotest.test_case "gh#1206 E121 no rename beside projected" `Quick test_obs_e121_no_rename_beside_projected;
      Alcotest.test_case "gh#1206 E121 rename when none"          `Quick test_obs_e121_rename_when_no_projected;
      Alcotest.test_case "day(time) lowers to a one-day span"
        `Quick test_covers_day_lowers_to_a_one_day_span;
      Alcotest.test_case "ending_on closes one day after the label"
        `Quick test_covers_ending_on_opens_before_the_label;
      Alcotest.test_case "closing_at closes AT the label"
        `Quick test_covers_closing_at_closes_at_the_label;
      Alcotest.test_case "closing_at without a width is E349"
        `Quick test_closing_at_without_a_width_is_rejected;
      Alcotest.test_case "window columns are themselves the declaration"
        `Quick test_window_columns_are_the_declaration;
      Alcotest.test_case "an undeclared incidence stream is E350"
        `Quick test_undeclared_incidence_stream_is_rejected;
      Alcotest.test_case "a prevalence stream declares nothing and compiles"
        `Quick test_prevalence_stream_declares_nothing_and_compiles;
      Alcotest.test_case "covers on a prevalence stream is E348"
        `Quick test_covers_on_a_prevalence_stream_is_rejected;
      Alcotest.test_case "window columns on a prevalence stream are E348"
        `Quick test_window_columns_on_a_prevalence_stream_are_rejected;
      Alcotest.test_case "E348 does not pile on after E341 (gh#875)"
        `Quick test_e348_does_not_pile_on_after_e341;
      Alcotest.test_case "half a window pair is E347"
        `Quick test_half_a_window_pair_is_rejected;
      Alcotest.test_case "a time column and a window pair is E347"
        `Quick test_two_sets_of_temporal_columns_are_rejected;
      Alcotest.test_case "covers alongside window columns is E347"
        `Quick test_covers_alongside_window_columns_is_rejected;
      Alcotest.test_case "covers naming another column is E347"
        `Quick test_covers_naming_another_column_is_rejected;
      Alcotest.test_case "day() given a width is E349"
        `Quick test_day_with_a_width_is_rejected;
      Alcotest.test_case "starting_on without a width is E349"
        `Quick test_starting_on_without_a_width_is_rejected;
      Alcotest.test_case "an unknown covers form is E349"
        `Quick test_unknown_covers_form_is_rejected;
      Alcotest.test_case "a column-valued width is E349, pointing at window columns"
        `Quick test_covers_width_naming_a_column_is_rejected;
    ];
  ]
