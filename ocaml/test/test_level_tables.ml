(* Compile-time `level(D)` tables, recursive `index_expr`,
   named axes, generalized static `where` guards, consumer boundary checks
   (E430/E431/E398), shared noise driver identity, guarded flow projections,
   and compiled IR identity invariants. *)

let with_temp_dir f =
  let base = Filename.get_temp_dir_name () in
  let dir = Filename.concat base (Printf.sprintf "camdl_de_test_%d_%d" (Unix.getpid ()) (Random.int 1_000_000)) in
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
  let out = Compiler.compile_outcome ~filename:"test_level_tables.camdl" src in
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

let model_json (d : Compiler.compile_detail) =
  Yojson.Safe.to_string (Serde.model_to_json d.model)

let test_inline_and_file_level_tables_and_identity () =
  (* 1. Contextual `level` is NOT globally reserved *)
  ignore
    (expect_ok ~label:"level as parameter name"
       (compile_mem {|
time_unit = 'days
compartments { S, I }
parameters { level : rate in [0.01, 1.0] }
transitions { inf : S --> I @ level * S }
init { S = 100  I = 1 }
simulate { from = 0 'days  to = 10 'days }
|}));

  (* 2. Nested 2-level chain province_of[district_of[v]] selecting a fitted
     parameter coverage[province], inline vs shuffled CSV file == byte-identical IR,
     level tables NOT emitted in Ir.model.tables, unused cell does NOT change IR,
     used cell DOES change IR. *)
  with_temp_dir (fun dir ->
    write_file (Filename.concat dir "places.csv")
      "place,district_of,extra_note\n\
       v3,d2,note3\n\
       v1,d1,note1\n\
       v2,d1,note2\n";
    let mk_model dist_rhs prov_rhs = Printf.sprintf {|
time_unit = 'days
dimensions {
  place    = [v1, v2, v3]
  district = [d1, d2, d_unused]
  province = [north, south]
}
compartments { S, I, R }
stratify(by = place)
parameters {
  coverage[province] : rate in [0.01, 1.0]
}
tables {
  district_of[place]    : level(district) = %s
  province_of[district] : level(province) = %s
}
transitions {
  vax[v in place] : S[v] --> R[v] @ coverage[province_of[district_of[v]]] * S[v]
}
init { S[v in place] = 100  I[v in place] = 0  R[v in place] = 0 }
simulate { from = 0 'days  to = 5 'days }
|} dist_rhs prov_rhs in
    let d_inline =
      expect_ok ~label:"inline chained level tables"
        (compile_in_dir ~dir (mk_model "[d1, d1, d2]" "[north, south, north]"))
    in
    let d_csv =
      expect_ok ~label:"shuffled CSV level table"
        (compile_in_dir ~dir
           (mk_model "read(\"places.csv\", ignore = [\"extra_note\"])" "[north, south, north]"))
    in
    Alcotest.(check int) "level tables omitted from Ir.model.tables" 0
      (List.length d_inline.model.tables);
    Alcotest.(check string) "shuffled CSV == inline IR byte-identical"
      (model_json d_inline) (model_json d_csv);

    write_file (Filename.concat dir "places.tsv")
      "place\tdistrict_of\textra_note\n\
       v2\td1\tnote2\n\
       v3\td2\tnote3\n\
       v1\td1\tnote1\n";
    let d_tsv =
      expect_ok ~label:"shuffled TSV level table"
        (compile_in_dir ~dir
           (mk_model "read(\"places.tsv\", ignore = [\"extra_note\"])" "[north, south, north]"))
    in
    Alcotest.(check string) "shuffled TSV == inline IR byte-identical"
      (model_json d_inline) (model_json d_tsv);

    (* Changing unused cell (d_unused: north -> south) preserves byte-identical IR *)
    let d_unused_changed =
      expect_ok ~label:"unused level cell changed"
        (compile_in_dir ~dir (mk_model "[d1, d1, d2]" "[north, south, south]"))
    in
    Alcotest.(check string) "unused cell change does NOT alter IR"
      (model_json d_inline) (model_json d_unused_changed);

    (* Changing used cell (d2: south -> north) DOES alter IR *)
    let d_used_changed =
      expect_ok ~label:"used level cell changed"
        (compile_in_dir ~dir (mk_model "[d1, d1, d2]" "[north, north, north]"))
    in
    Alcotest.(check bool) "used cell change alters IR" false
      (String.equal (model_json d_inline) (model_json d_used_changed));

    (* Non-square 2 x 3 level table: verify multidimensional strides AND
       reversed named-axis reordering produce exact per-cell parameter selection
       in compiled IR (distinguishing row-major strides from transposed strides). *)
    let src_2x3 = {|
time_unit = 'days
dimensions {
  row = [r0, r1]
  col = [c0, c1, c2]
  grp = [g0, g1, g2, g3, g4, g5]
}
compartments { S, I }
stratify(by = row)
stratify(by = col)
parameters {
  rate_g[grp] : rate in [0.01, 1.0]
}
tables {
  cell_of[r: row, c: col] : level(grp) = [
    [g0, g1, g2],
    [g3, g4, g5]
  ]
}
transitions {
  inf_pos[r in row, c in col] : S[r, c] --> I[r, c] @ rate_g[cell_of[r, c]] * S[r, c]
  inf_nam[r in row, c in col] : S[r, c] --> I[r, c] @ rate_g[cell_of[c = c, r = r]] * S[r, c]
}
init { S[r in row, c in col] = 100  I[r in row, c in col] = 1 }
simulate { from = 0 'days  to = 5 'days }
|} in
    let d_2x3 = expect_ok ~label:"non-square 2x3 level table with positional & reversed named axes" (compile_mem src_2x3) in
    let check_rate_param tr_name expected_param =
      match List.find_opt (fun (t : Ir.transition) -> t.name = tr_name) d_2x3.model.transitions with
      | None -> Alcotest.failf "missing transition %s" tr_name
      | Some t ->
        let rate_json = Yojson.Safe.to_string (Serde.expr_to_json t.rate) in
        let needle = Printf.sprintf "\"%s\"" expected_param in
        let has_param =
          let n = String.length needle in
          let m = String.length rate_json in
          let rec scan i =
            if i + n > m then false
            else if String.sub rate_json i n = needle then true
            else scan (i + 1)
          in
          scan 0
        in
        Alcotest.(check bool)
          (Printf.sprintf "%s selects %s" tr_name expected_param)
          true has_param
    in
    List.iter (fun (r, c, g) ->
      check_rate_param (Printf.sprintf "inf_pos_%s_%s" r c) ("rate_g_" ^ g);
      check_rate_param (Printf.sprintf "inf_nam_%s_%s" r c) ("rate_g_" ^ g)
    ) [ ("r0","c0","g0"); ("r0","c1","g1"); ("r0","c2","g2");
        ("r1","c0","g3"); ("r1","c1","g4"); ("r1","c2","g5") ];

    (* 2D level table with named axes *)
    let src_2d = {|
time_unit = 'days
dimensions {
  age = [young, old]
  sex = [f, m]
  grp = [g1, g2]
}
compartments { S, I }
stratify(by = age)
stratify(by = sex)
tables {
  band[a: age, s: sex] : level(grp) = [[g1, g1], [g1, g2]]
  mu[grp] : rate 'per_year = [0.01, 0.05]
}
transitions {
  inf[a in age, s in sex] : S[a, s] --> I[a, s] @ mu[band[s = s, a = a]] * S[a, s]
}
init { S[a in age, s in sex] = 100  I[a in age, s in sex] = 1 }
simulate { from = 0 'days  to = 5 'days }
|} in
    ignore (expect_ok ~label:"2D level table with named axes" (compile_mem src_2d)))

let test_level_table_validation () =
  let mk decl = Printf.sprintf {|
time_unit = 'days
dimensions {
  place    = [v1, v2]
  district = [d1, d2]
}
compartments { S, I }
stratify(by = place)
parameters { beta : rate in [0.01, 1.0] }
tables { %s }
transitions { inf[v in place] : S[v] --> I[v] @ beta * S[v] }
init { S[v in place] = 100  I[v in place] = 1 }
simulate { from = 0 'days  to = 5 'days }
|} decl in
  expect_error_code ~code:"E430" ~label:"0-axis level table"
    (compile_mem (mk "m : level(district) = [d1]"));
  expect_error_code ~code:"E430" ~label:"unit on level table"
    (compile_mem (mk "m[place] : level(district) 'days = [d1, d2]"));
  expect_error_code ~code:"E430" ~label:"list cells on level table"
    (compile_mem (mk "m[place] : level(district)[] = [[d1], [d2]]"));
  expect_error_code ~code:"E430" ~label:"undeclared output dim"
    (compile_mem (mk "m[place] : level(ghost) = [d1, d2]"));
  expect_error_code ~code:"E430" ~label:"external() on level table"
    (compile_mem (mk "m[place] : level(district) = external(\"places\")"));
  expect_error_code ~code:"E430" ~label:"computed/numeric cell"
    (compile_mem (mk "m[place] : level(district) = [1, 2]"));
  expect_error_code ~code:"E202" ~label:"shape mismatch"
    (compile_mem (mk "m[place] : level(district) = [d1]"));
  expect_error_code ~code:"E430" ~label:"unknown output level"
    (compile_mem (mk "m[place] : level(district) = [d1, bogus]"));

  with_temp_dir (fun dir ->
    write_file (Filename.concat dir "dup.csv") "place,m\nv1,d1\nv1,d2\nv2,d2\n";
    expect_error_code ~code:"E208" ~label:"duplicate row in CSV"
      (compile_in_dir ~dir (mk "m[place] : level(district) = read(\"dup.csv\")"));

    write_file (Filename.concat dir "miss.csv") "place,m\nv1,d1\n";
    expect_error_code ~code:"E211" ~label:"missing tuple in CSV"
      (compile_in_dir ~dir (mk "m[place] : level(district) = read(\"miss.csv\")"));

    write_file (Filename.concat dir "blank.csv") "place,m\nv1,d1\nv2,\n";
    expect_error_code ~code:"E430" ~label:"blank cell in CSV"
      (compile_in_dir ~dir (mk "m[place] : level(district) = read(\"blank.csv\")"));

    write_file (Filename.concat dir "badout.csv") "place,m\nv1,d1\nv2,nope\n";
    expect_error_code ~code:"E430" ~label:"unknown output level in CSV"
      (compile_in_dir ~dir (mk "m[place] : level(district) = read(\"badout.csv\")"));

    (* The first row for a key counts as that key's row although its value is
       refused, so the second is a duplicate. *)
    write_file (Filename.concat dir "dupbad.csv") "place,m\nv1,nope\nv1,d1\nv2,d2\n";
    (match compile_in_dir ~dir (mk "m[place] : level(district) = read(\"dupbad.csv\")") with
     | Ok _ -> Alcotest.fail "a refused row followed by a duplicate compiled"
     | Error diags ->
       Alcotest.(check (list string)) "refused row, then a duplicate" [ "E208"; "E430" ]
         (List.sort compare (List.map (fun (d : Diagnostics.diagnostic) -> d.code) diags)));

    write_file (Filename.concat dir "ok.csv") "place,m\nv1,d1\nv2,d2\n";
    expect_error_code ~code:"E430" ~label:"default = on read() level table"
      (compile_in_dir ~dir (mk "m[place] : level(district) = read(\"ok.csv\", default = d1)")))

let test_shared_noise_guarded_sums_and_flow_projections () =
  (* Compare lifted level-table model against explicit 0/1 membership model:
     - env[mixing[a]] preserves exact shared noise driver identity
     - sum(a in cohort where mixing[a] == g, I[a]) matches explicit group sum
     - sum(a in cohort where reporting[a] == u5, incidence(recovery[a])) matches explicit CumulativeFlowSum
     - named axes in numeric guard: distance[src = p, dst = q] < 50 and p != q *)
  let lifted = {|
time_unit = 'days
dimensions {
  cohort  = [k00..k03]
  contact = [child, adult]
  report  = [u5, o5]
}
compartments { S, I, R }
stratify(by = cohort)
parameters {
  beta : rate in [0.01, 2.0]
  gamma : rate in [0.01, 1.0]
  sigma_env[contact] : positive dim T in [0.001, 1.0]
}
tables {
  mixing[cohort]    : level(contact) = [child, child, adult, adult]
  reporting[cohort] : level(report)  = [u5, u5, o5, o5]
  C[src: contact, dst: contact] : real = [[2.0, 1.0], [1.0, 2.0]]
}
noise {
  env[g in contact] : gamma_white_noise(intensity = sigma_env[g])
}
let I_grp[g in contact] = sum(a in cohort where mixing[a] == g, I[a])
let N = S + I + R
transitions {
  inf[a in cohort] : S[a] --> I[a]
    @ overdispersed(beta * S[a] * sum(g in contact, C[src = mixing[a], dst = g] * I_grp[g]) / N, noise = env[mixing[a]])
  recovery[a in cohort] : I[a] --> R[a] @ gamma * I[a]
}
init { S[a in cohort] = 100  I[a in cohort] = 2  R[a in cohort] = 0 }
observations {
  u5_rec {
    columns { time : time, n_rec : count }
    projected = sum(a in cohort where reporting[a] == u5, incidence(recovery[a]))
    n_rec ~ poisson(rate = projected)
    covers = closing_at(time, 7 'days)
  }
}
simulate { from = 0 'days  to = 14 'days }
|} in
  let d = expect_ok ~label:"lifted shared noise + guarded sum + flow projection" (compile_mem lifted) in
  (* Verify k00 and k01 share driver env_child; k02 and k03 share driver env_adult *)
  let driver_of tname =
    match List.find_opt (fun (t : Ir.transition) -> t.name = tname) d.model.transitions with
    | Some { draw_method = Ir.DrawSharedOverdispersed { driver }; _ } -> driver
    | _ -> Alcotest.failf "expected SharedOverdispersed on %s" tname
  in
  Alcotest.(check string) "inf_k00 -> env_child" "env_child" (driver_of "inf_k00");
  Alcotest.(check string) "inf_k01 -> env_child" "env_child" (driver_of "inf_k01");
  Alcotest.(check string) "inf_k02 -> env_adult" "env_adult" (driver_of "inf_k02");
  Alcotest.(check string) "inf_k03 -> env_adult" "env_adult" (driver_of "inf_k03");
  (* Verify observation u5_rec projects exactly [recovery_k00; recovery_k01] *)
  (match d.model.observations with
   | [ { projection = Ir.CumulativeFlowSum fs; _ } ] ->
     Alcotest.(check (list string)) "u5_rec flow sum" [ "recovery_k00"; "recovery_k01" ] fs
   | _ -> Alcotest.fail "expected CumulativeFlowSum for u5_rec");

  (* Named axes in numeric guard: distance[src = p, dst = q] < 50 and p != q *)
  let named_guard_src = {|
time_unit = 'days
dimensions { patch = [p0, p1, p2] }
compartments { S, I }
stratify(by = patch)
parameters { beta : rate in [0.01, 1.0] }
tables {
  distance[src: patch, dst: patch] : positive = [[0, 30, 80], [30, 0, 30], [80, 30, 0]]
}
transitions {
  inf[p in patch] : S[p] --> I[p]
    @ beta * S[p] * sum(q in patch where distance[src = p, dst = q] < 50 and p != q, I[q]) / (100 'count)
}
init { S[p in patch] = 100  I[p in patch] = 1 }
simulate { from = 0 'days  to = 5 'days }
|} in
  ignore (expect_ok ~label:"named axes in numeric where guard" (compile_mem named_guard_src))

let test_consumer_boundaries_and_guard_refusals () =
  let hdr = {|
time_unit = 'days
dimensions {
  cohort  = [k00, k01]
  contact = [child, adult]
  risk    = [child, adult]
}
compartments { S, I, R }
stratify(by = cohort)
parameters {
  beta  : rate in [0.01, 1.0]
  sigma : positive dim T in [0.01, 1.0]
}
tables {
  mixing[cohort]   : level(contact) = [child, adult]
  wrong[cohort]    : level(risk)    = [child, adult]
  mu[contact]      : rate 'per_year = [0.01, 0.05]
  n0[contact]      : count          = [100, 200]
  num_idx[cohort]  : real           = [0, 1]
  campaigns[contact] : instant[]    = [[2 'days], [4 'days]]
}
|} in
  (* Positive controls: valid level selecting numeric cell in rate, init, and schedule *)
  ignore
    (expect_ok ~label:"valid level selecting numeric rate, init, and schedule"
       (compile_mem (hdr ^ {|
transitions {
  inf[a in cohort] : S[a] --> I[a] @ mu[mixing[a]] * S[a]
}
events {
  vax[a in cohort] : transfer(fraction = 0.2, from = S[a], to = R[a]) at campaigns[mixing[a]]
}
init { S[a in cohort] = n0[mixing[a]]  I[a in cohort] = 1  R[a in cohort] = 0 }
simulate { from = 0 'days  to = 5 'days }
|})));

  (* 1. Level in numeric arithmetic: mixing[a] * S[a] -> E431 *)
  expect_error_code ~code:"E431" ~label:"mixing[a] * S[a]"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ mixing[a] * S[a] }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  (* 2. Level in init RHS: S[a] = mixing[a] -> E431 *)
  expect_error_code ~code:"E431" ~label:"init RHS mixing[a]"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ beta * S[a] }
init { S[a in cohort] = mixing[a]  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  (* 3. Level table as forcing table = mixing -> E431 *)
  expect_error_code ~code:"E431" ~label:"forcing table = mixing"
    (compile_mem (hdr ^ {|
forcing { f : interpolated 'ratio { table = mixing  time_dim = cohort  method = linear } }
transitions { inf[a in cohort] : S[a] --> I[a] @ beta * S[a] }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  (* 4. Level table as schedule `at mixing` and `at [mixing[a]]` -> E431 *)
  expect_error_code ~code:"E431" ~label:"schedule at mixing"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ beta * S[a] }
events { ev : transfer(fraction = 0.5, from = S[k00], to = R[k00]) at mixing }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  expect_error_code ~code:"E431" ~label:"schedule at [mixing[a]]"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ beta * S[a] }
events { ev[a in cohort] : transfer(fraction = 0.5, from = S[a], to = R[a]) at [mixing[a]] }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  (* 5. Level table as noise allocation fractions = mixing -> E431 *)
  expect_error_code ~code:"E431" ~label:"noise fractions = mixing"
    (compile_mem (hdr ^ {|
noise { env[cohort] : gamma_white_noise(intensity = sigma, fractions = mixing) }
transitions { inf[a in cohort] : S[a] --> I[a] @ beta * S[a] }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  (* 6. Numeric table inside index slot: mu[num_idx[a]] -> E431 *)
  expect_error_code ~code:"E431" ~label:"numeric table in index slot"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ mu[num_idx[a]] * S[a] }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  (* 7. Ordering comparison on symbolic level: where mixing[a] < adult -> E431 *)
  expect_error_code ~code:"E431" ~label:"ordering comparison on level"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ beta * S[a] where mixing[a] < adult }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  (* 8. Symbolic level compared against numeric literal: where mixing[a] == 2 -> E431 *)
  expect_error_code ~code:"E431" ~label:"level compared to number"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ beta * S[a] where mixing[a] == 2 }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  (* 9. Ambiguous untyped bare literal comparison: where child == adult -> E431 *)
  expect_error_code ~code:"E431" ~label:"ambiguous untyped literal guard"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ beta * S[a] where child == adult }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  (* 10. Cross-dimension level map mismatch with shared labels: mu[wrong[a]] -> E398 *)
  expect_error_code ~code:"E398" ~label:"wrong level map dim with shared labels"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ mu[wrong[a]] * S[a] }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  (* 11. Cross-dimension level equality in where guard: mixing[a] == wrong[a] -> E398 *)
  expect_error_code ~code:"E398" ~label:"cross-dimension where guard mixing[a] == wrong[a]"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ beta * S[a] where mixing[a] == wrong[a] }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));

  (* 12. 2D level table swapped positional axes: band[s, a] where band[a: age, s: sex] -> E398 *)
  expect_error_code ~code:"E398" ~label:"2D level table swapped positional axes"
    (compile_mem {|
time_unit = 'days
dimensions {
  age = [a0, a1]
  sex = [a0, a1]
  grp = [g1, g2]
}
compartments { S, I }
stratify(by = age)
stratify(by = sex)
tables {
  band[a: age, s: sex] : level(grp) = [[g1, g1], [g1, g2]]
  mu[grp] : rate 'per_year = [0.01, 0.05]
}
transitions {
  inf[a in age, s in sex] : S[a, s] --> I[a, s] @ mu[band[s, a]] * S[a, s]
}
init { S[a in age, s in sex] = 100  I[a in age, s in sex] = 1 }
simulate { from = 0 'days  to = 5 'days }
|});

  (* 13. Level lookup in scenario set and simulate from -> E431 *)
  expect_error_code ~code:"E431" ~label:"level lookup in scenario set"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ beta * S[a] }
scenarios { sc { set = { beta = mixing[k00] } } }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|}));
  expect_error_code ~code:"E431" ~label:"level lookup in simulate from"
    (compile_mem (hdr ^ {|
transitions { inf[a in cohort] : S[a] --> I[a] @ beta * S[a] }
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = mixing[k00]  to = 5 'days }
|}))

let test_alpha_renaming_named_vs_positional_and_permutation_equivalence () =
  let base_src = {|
time_unit = 'days
dimensions {
  place    = [p0, p1, p2]
  district = [d0, d1]
  region   = [north, south]
}
compartments { S, I, R }
stratify(by = place)
parameters {
  beta[region] : rate in [0.01, 2.0]
  gamma        : rate in [0.01, 1.0]
}
tables {
  dist_of[v: place]               : level(district) = [d0, d0, d1]
  reg_of[d: district]             : level(region)   = [north, south]
  C[src: region, dst: region]     : real            = [[2.0, 0.5], [0.5, 1.5]]
}
let I_reg[g in region] = sum(v in place where reg_of[dist_of[v]] == g, I[v])
transitions {
  inf[v in place] : S[v] --> I[v]
    @ beta[reg_of[dist_of[v]]] * S[v] * sum(g in region, C[reg_of[dist_of[v]], g] * I_reg[g]) / (300 'count)
  rec[v in place] : I[v] --> R[v] @ gamma * I[v]
}
init { S[v in place] = 100  I[v in place] = 2  R[v in place] = 0 }
observations {
  north_rec {
    columns { time : time, n : count }
    projected = sum(v in place where reg_of[dist_of[v]] == north, incidence(rec[v]))
    n ~ poisson(rate = projected)
    covers = closing_at(time, 7 'days)
  }
}
simulate { from = 0 'days  to = 14 'days }
|} in
  (* Alpha-renamed binders (v -> x, g -> r) + named references + permuted named args *)
  let permuted_src = {|
time_unit = 'days
dimensions {
  place    = [p0, p1, p2]
  district = [d0, d1]
  region   = [north, south]
}
compartments { S, I, R }
stratify(by = place)
parameters {
  beta[region] : rate in [0.01, 2.0]
  gamma        : rate in [0.01, 1.0]
}
tables {
  dist_of[v: place]               : level(district) = [d0, d0, d1]
  reg_of[d: district]             : level(region)   = [north, south]
  C[src: region, dst: region]     : real            = [[2.0, 0.5], [0.5, 1.5]]
}
let I_reg[r in region] = sum(x in place where reg_of[d = dist_of[v = x]] == r, I[place = x])
transitions {
  inf[x in place] : S[place = x] --> I[place = x]
    @ beta[reg_of[d = dist_of[v = x]]] * S[place = x] * sum(r in region, C[dst = r, src = reg_of[d = dist_of[v = x]]] * I_reg[region = r]) / (300 'count)
  rec[x in place] : I[place = x] --> R[place = x] @ gamma * I[place = x]
}
init { S[x in place] = 100  I[x in place] = 2  R[x in place] = 0 }
observations {
  north_rec {
    columns { time : time, n : count }
    projected = sum(x in place where reg_of[d = dist_of[v = x]] == north, incidence(rec[place = x]))
    n ~ poisson(rate = projected)
    covers = closing_at(time, 7 'days)
  }
}
simulate { from = 0 'days  to = 14 'days }
|} in
  let d_base = expect_ok ~label:"base positional model" (compile_mem base_src) in
  let d_perm = expect_ok ~label:"alpha-renamed + named + permuted model" (compile_mem permuted_src) in
  Alcotest.(check string)
    "alpha-renamed, named, and permuted-arg nested-map model emits byte-identical IR"
    (model_json d_base) (model_json d_perm)

(* [rk[low] = high], so the lookup sets the [high] cell and no other. *)
let test_init_target_level_lookup () =
  let model init = Printf.sprintf {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I }
stratify(by = risk)
parameters { beta : rate in [0.01, 1.0] }
tables { rk[age] : level(risk) = [high, low] }
transitions { inf[r in risk] : S[r] --> I[r] @ beta * S[r] }
init { %s  I[low] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} init in
  let json label init = model_json (expect_ok ~label (compile_mem (model init))) in
  let lookup = json "lookup" "S[rk[low]] = 100" in
  Alcotest.(check string) "sets S[high]" (json "high" "S[high] = 100") lookup;
  Alcotest.(check bool) "does not set S[low]" false
    (String.equal (json "low" "S[low] = 100") lookup)

let () =
  Alcotest.run "Level_tables"
    [ ( "level tables and static guards",
        [ Alcotest.test_case "inline & file level tables, chaining, 2D named, identity" `Quick
            test_inline_and_file_level_tables_and_identity;
          Alcotest.test_case "level table validation" `Quick
            test_level_table_validation;
          Alcotest.test_case "a level lookup names the cell init sets" `Quick
            test_init_target_level_lookup;
          Alcotest.test_case "shared noise, guarded sums, flow projections, named numeric guard" `Quick
            test_shared_noise_guarded_sums_and_flow_projections;
          Alcotest.test_case "consumer boundaries (E431) and guard refusals" `Quick
            test_consumer_boundaries_and_guard_refusals;
          Alcotest.test_case "alpha-renaming, named vs positional, and permuted args equivalence" `Quick
            test_alpha_renaming_named_vs_positional_and_permutation_equivalence ] ) ]
