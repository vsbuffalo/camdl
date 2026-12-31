(* Compile-time `level(D)` tables, the index lookups they serve and the `where`
   guards that compare levels: what each compiles to. The refusals are fixtures
   under golden/diagnostics/semantic/{tables,references,guards}/. *)

open Compile_support

let names = Alcotest.(check (list string))

(* The names a transition's rate reads that start with [prefix], sorted. *)
let rate_reads d transition_name prefix =
  let rec strings = function
    | `String s -> [ s ]
    | `List l -> List.concat_map strings l
    | `Assoc fields -> List.concat_map (fun (_, v) -> strings v) fields
    | _ -> [] in
  strings (Serde.expr_to_json (transition d transition_name).rate)
  |> List.filter (String.starts_with ~prefix)
  |> List.sort_uniq compare

let test_level_is_not_reserved () =
  ignore (compile_ok ~label:"a parameter named level" {|
time_unit = 'days
compartments { S, I }
parameters { level : rate in [0.01, 1.0] }
transitions { inf : S --> I @ level * S }
init { S = 100  I = 1 }
simulate { from = 0 'days  to = 10 'days }
|})

(* `province_of[district_of[v]]` picks the parameter of each place. *)
let chained ~district_of ~province_of = Printf.sprintf {|
time_unit = 'days
dimensions {
  place    = [v1, v2, v3]
  district = [d1, d2, d_unused]
  province = [north, south]
}
compartments { S, R }
stratify(by = place)
parameters { coverage[province] : rate in [0.01, 1.0] }
tables {
  district_of[place]    : level(district) = %s
  province_of[district] : level(province) = %s
}
transitions {
  vax[v in place] : S[v] --> R[v] @ coverage[province_of[district_of[v]]] * S[v]
}
init { S[v in place] = 100 }
simulate { from = 0 'days  to = 5 'days }
|} district_of province_of

let test_nested_lookups_from_text_and_files () =
  with_temp_dir (fun dir ->
    write_file (Filename.concat dir "places.csv")
      "place,district_of,extra_note\nv3,d2,note3\nv1,d1,note1\nv2,d1,note2\n";
    write_file (Filename.concat dir "places.tsv")
      "place\tdistrict_of\textra_note\nv2\td1\tnote2\nv3\td2\tnote3\nv1\td1\tnote1\n";
    let compile ?(province_of = "[north, south, north]") label district_of =
      compile_ok ~dir ~label (chained ~district_of ~province_of) in
    let inline = compile "inline" "[d1, d1, d2]" in
    names "v2 is in d1, in the north" [ "coverage_north" ]
      (rate_reads inline "vax_v2" "coverage");
    names "v3 is in d2, in the south" [ "coverage_south" ]
      (rate_reads inline "vax_v3" "coverage");
    Alcotest.(check int) "no table reaches the IR" 0 (List.length inline.model.tables);
    let same label d = Alcotest.(check string) label (model_json inline) (model_json d) in
    same "a CSV file with shuffled rows"
      (compile "csv" {|read("places.csv", ignore = ["extra_note"])|});
    same "a TSV file with shuffled rows"
      (compile "tsv" {|read("places.tsv", ignore = ["extra_note"])|});
    same "another value in a cell nothing reads"
      (compile "unused" "[d1, d1, d2]" ~province_of:"[north, south, south]");
    Alcotest.(check bool) "another value in a cell a rate reads" false
      (String.equal (model_json inline)
         (model_json (compile "used" "[d1, d1, d2]" ~province_of:"[north, north, north]"))))

(* Every cell of a 2 x 3 table holds a level of its own, so a transposed or
   misaligned lookup selects another parameter. *)
let test_two_axis_lookup () =
  let src = {|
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
  let d = compile_ok ~label:"2 x 3 table" src in
  List.iter (fun (cell, group) ->
    List.iter (fun family ->
      names (family ^ cell) [ "rate_g_" ^ group ] (rate_reads d (family ^ cell) "rate_g"))
      [ "inf_pos_"; "inf_nam_" ])
    [ "r0_c0", "g0"; "r0_c1", "g1"; "r0_c2", "g2";
      "r1_c0", "g3"; "r1_c1", "g4"; "r1_c2", "g5" ]

(* One dimension on two labelled axes, and a file with a column per axis. The
   table is not symmetric, so the two axes cannot be exchanged. *)
let test_two_axis_file_over_one_dimension () =
  let model cells = Printf.sprintf {|
time_unit = 'days
dimensions { place = [v1, v2]  band = [near, mid, far, away] }
compartments { S, I }
stratify(by = place)
parameters { k[band] : rate in [0.01, 1.0] }
tables { reach[src: place, dst: place] : level(band) = %s }
transitions {
  move[p in place, q in place] : S[p] --> I[q] @ k[reach[dst = q, src = p]] * S[p]
}
init { S[p in place] = 100 }
simulate { from = 0 'days  to = 5 'days }
|} cells in
  with_temp_dir (fun dir ->
    write_file (Filename.concat dir "reach.tsv")
      "dst\treach\tsrc\nv1\tfar\tv2\nv2\taway\tv2\nv2\tmid\tv1\nv1\tnear\tv1\n";
    let d = compile_ok ~dir ~label:"file" (model {|read("reach.tsv")|}) in
    names "from v1 to v2" [ "k_mid" ] (rate_reads d "move_v1_v2" "k_");
    names "from v2 to v1" [ "k_far" ] (rate_reads d "move_v2_v1" "k_");
    Alcotest.(check string) "the nested list, first axis outermost"
      (model_json (compile_ok ~label:"inline" (model "[[near, mid], [far, away]]")))
      (model_json d))

(* A level table picks the noise driver of a transition, the members of a sum
   and the flows of an observation. *)
let test_groups_of_a_level_table () =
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
  let d = compile_ok ~label:"grouped model" lifted in
  let driver name =
    match (transition d name).draw_method with
    | Ir.DrawSharedOverdispersed { driver } -> driver
    | _ -> Alcotest.failf "%s has no shared driver" name in
  names "drivers" [ "env_child"; "env_child"; "env_adult"; "env_adult" ]
    (List.map driver [ "inf_k00"; "inf_k01"; "inf_k02"; "inf_k03" ]);
  match d.model.observations with
  | [ { projection = Ir.CumulativeFlowSum flows; _ } ] ->
    names "flows of the stream" [ "recovery_k00"; "recovery_k01" ] flows
  | _ -> Alcotest.fail "expected one stream that sums flows"

(* The members of a sum that a numeric guard with named axes keeps. The table
   is not symmetric: only the pair (p1, p0) is near in one direction alone. *)
let test_numeric_guard_with_named_axes () =
  let d = compile_ok ~label:"named axes in a guard" {|
time_unit = 'days
dimensions { patch = [p0, p1, p2] }
compartments { S, I }
stratify(by = patch)
parameters { beta : rate in [0.01, 1.0] }
tables {
  distance[src: patch, dst: patch] : positive = [[0, 70, 80], [30, 0, 30], [80, 30, 0]]
}
transitions {
  inf[p in patch] : S[p] --> I[p]
    @ beta * S[p] * (1 + sum(q in patch where distance[dst = q, src = p] < 50 and p != q, I[q]) / (100 'count))
}
init { S[p in patch] = 100  I[p in patch] = 1 }
simulate { from = 0 'days  to = 5 'days }
|} in
  names "none near p0" [] (rate_reads d "inf_p0" "I_");
  names "p0 and p2 near p1" [ "I_p0"; "I_p2" ] (rate_reads d "inf_p1" "I_");
  names "p1 near p2" [ "I_p1" ] (rate_reads d "inf_p2" "I_")

(* Guards on levels keep the same members in every kind of family. *)
let test_level_guards_select_members () =
  let d = compile_ok ~label:"level guards" {|
time_unit = 'days
dimensions { cohort = [k0, k1, k2]  contact = [child, adult] }
compartments { S, I }
stratify(by = cohort)
parameters { beta : rate in [0.01, 1.0] }
tables { mixing[cohort] : level(contact) = [child, child, adult] }
transitions {
  within[a in cohort, b in cohort] : S[a] --> I[b] @ beta * S[a] where mixing[a] == mixing[b]
  across[a in cohort, b in cohort] : S[a] --> I[b] @ beta * S[a] where mixing[a] != mixing[b]
}
events {
  school[a in cohort] : transfer(fraction = 0.1, from = S[a], to = I[a]) at [1] where mixing[a] == child
}
interventions {
  work[a in cohort] : transfer(fraction = 0.1, from = S[a], to = I[a]) at [2] where mixing[a] != child
}
init { S[a in cohort] = 100  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|} in
  names "transitions"
    [ "within_k0_k0"; "within_k0_k1"; "within_k1_k0"; "within_k1_k1"; "within_k2_k2";
      "across_k0_k2"; "across_k1_k2"; "across_k2_k0"; "across_k2_k1" ]
    (transition_names d);
  names "events and interventions" [ "school_k0"; "school_k1"; "work_k2" ]
    (List.sort compare (event_names d))

(* A level lookup selects a number wherever a number is read: a rate, an
   initial condition and a schedule. *)
let test_a_lookup_selects_numbers () =
  let model rate init at = Printf.sprintf {|
time_unit = 'days
dimensions { cohort = [k00, k01]  contact = [child, adult] }
compartments { S, I }
stratify(by = cohort)
tables {
  mixing[cohort]     : level(contact) = [adult, child]
  mu[contact]        : rate 'per_day  = [0.1, 0.5]
  n0[contact]        : count          = [100, 200]
  campaigns[contact] : instant[]      = [[2 'days], [4 'days]]
}
transitions { inf[a in cohort] : S[a] --> I[a] @ mu[%s] * S[a] }
events { vax[a in cohort] : transfer(fraction = 0.2, from = S[a], to = I[a]) at campaigns[%s] }
init { S[a in cohort] = n0[%s]  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|} rate at init in
  let by_lookup = compile_ok ~label:"lookups" (model "mixing[a]" "mixing[a]" "mixing[a]") in
  names "schedules" [ "vax_k00 4"; "vax_k01 2" ]
    (List.map (fun (iv : Ir.intervention) ->
       match iv.fire with
       | Ir.Scheduled (Ir.AtTimes [ t ]) -> Printf.sprintf "%s %g" iv.name t
       | _ -> iv.name) by_lookup.model.interventions);
  (* The numbers of each cohort, written out. *)
  let written = compile_ok ~label:"written out" {|
time_unit = 'days
dimensions { cohort = [k00, k01] }
compartments { S, I }
stratify(by = cohort)
tables {
  mu[cohort] : rate 'per_day = [0.5, 0.1]
  n0[cohort] : count         = [200, 100]
  campaigns[cohort] : instant[] = [[4 'days], [2 'days]]
}
transitions { inf[a in cohort] : S[a] --> I[a] @ mu[a] * S[a] }
events { vax[a in cohort] : transfer(fraction = 0.2, from = S[a], to = I[a]) at campaigns[a] }
init { S[a in cohort] = n0[a]  I[a in cohort] = 1 }
simulate { from = 0 'days  to = 5 'days }
|} in
  let numbers (d : Compiler.compile_detail) = Constant_fold.fold_model d.model in
  let part f = (f (numbers by_lookup), f (numbers written)) in
  let same label (a, b) = Alcotest.(check bool) label true (a = b) in
  same "rates" (part (fun (m : Ir.model) ->
    List.map (fun (t : Ir.transition) -> t.rate) m.transitions));
  names "initial values: S_k00 reads the cell of adult" [ "S_k00 1"; "S_k01 0" ]
    (List.filter_map (fun (name, spec) ->
       match Ir.init_spec_exprs spec with
       | [ Ir.TableLookup ("n0", [ Ir.Const cell ]) ] -> Some (Printf.sprintf "%s %g" name cell)
       | _ -> None) by_lookup.model.initial_conditions)

(* Other names for the index variables, named axes, and named arguments in
   another order. *)
let test_index_spellings_are_one_model () =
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
  Alcotest.(check string) "one model"
    (model_json (compile_ok ~label:"positional" base_src))
    (model_json (compile_ok ~label:"named and renamed" permuted_src))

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
  let json label init = model_json (compile_ok ~label (model init)) in
  let lookup = json "lookup" "S[rk[low]] = 100" in
  Alcotest.(check string) "sets S[high]" (json "high" "S[high] = 100") lookup;
  Alcotest.(check bool) "does not set S[low]" false
    (String.equal (json "low" "S[low] = 100") lookup)

let () =
  let case name f = Alcotest.test_case name `Quick f in
  Alcotest.run "Level_tables"
    [ "level tables and static guards",
      [ case "nested lookups, from text and from files" test_nested_lookups_from_text_and_files;
        case "a lookup over two axes" test_two_axis_lookup;
        case "a file over two axes of one dimension" test_two_axis_file_over_one_dimension;
        case "a lookup names the cell init sets" test_init_target_level_lookup;
        case "a lookup selects a rate, a value and a schedule" test_a_lookup_selects_numbers;
        case "groups: noise, sums and flows" test_groups_of_a_level_table;
        case "a numeric guard with named axes" test_numeric_guard_with_named_axes;
        case "level guards select members" test_level_guards_select_members;
        case "spellings of an index" test_index_spellings_are_one_model;
        case "level is not a reserved word" test_level_is_not_reserved ] ]
