(* Reparameterizations compiler + autodiff + diagnostics test suite. *)

open Ir

let eval_map_expr (consts : (string * float) list) (vars : float array) (shared : float array) (e : map_expr) : float =
  let rec go = function
    | MConst v -> v
    | MVar i -> vars.(i)
    | MShared i -> shared.(i)
    | MConstRef c -> List.assoc c consts
    | MUnOp { op; arg } ->
      let a = go arg in
      (match op with
       | Neg -> -. a | Exp -> exp a | Log -> log a | Sqrt -> sqrt a
       | Abs -> abs_float a | Floor -> floor a | Ceil -> ceil a
       | Sin -> sin a | Cos -> cos a | Tanh -> tanh a)
    | MBinOp { op; left; right } ->
      let l = go left and r = go right in
      (match op with
       | Add -> l +. r | Sub -> l -. r | Mul -> l *. r | Div -> l /. r
       | Pow -> l ** r | Mod -> Float.rem l r | Min -> Float.min l r | Max -> Float.max l r
       | Eq -> if l = r then 1.0 else 0.0
       | Neq -> if l <> r then 1.0 else 0.0
       | Lt -> if l < r then 1.0 else 0.0
       | Gt -> if l > r then 1.0 else 0.0
       | Le -> if l <= r then 1.0 else 0.0
       | Ge -> if l >= r then 1.0 else 0.0)
    | MCond { pred; then_; else_ } ->
      if go pred > 0.0 then go then_ else go else_
  in
  go e

let eval_shared consts vars shared_exprs =
  let n = List.length shared_exprs in
  let buf = Array.make n 0.0 in
  List.iteri (fun i e -> buf.(i) <- eval_map_expr consts vars buf e) shared_exprs;
  buf

let eval_jac consts q (rp : reparameterization) =
  let sh = eval_shared consts q rp.rp_to_model_shared in
  List.map (List.map (function
    | MZero -> 0.0
    | MExpr e -> eval_map_expr consts q sh e)) rp.rp_jacobian

let eval_second_derivs consts q (rp : reparameterization) =
  let sh = eval_shared consts q rp.rp_to_model_shared in
  let k = List.length rp.rp_coordinates in
  let tbl = Hashtbl.create 16 in
  List.iter (fun (sd : map_second_deriv) ->
    Alcotest.(check bool) "col <= wrt" true (sd.msd_col <= sd.msd_wrt);
    Alcotest.(check bool) "indices in bounds" true (sd.msd_row < k && sd.msd_col < k && sd.msd_wrt < k);
    match sd.msd_deriv with
    | MSDExpr e ->
      let v = eval_map_expr consts q sh e in
      Hashtbl.replace tbl (sd.msd_row, sd.msd_col, sd.msd_wrt) v;
      Hashtbl.replace tbl (sd.msd_row, sd.msd_wrt, sd.msd_col) v
    | MSDUnsupported msg ->
      Alcotest.failf "unexpected unsupported second derivative (%d,%d,%d): %s"
        sd.msd_row sd.msd_col sd.msd_wrt msg
  ) rp.rp_second_derivatives;
  tbl

let compile_ok src =
  match Compiler.compile ~name:"test" ~filename:"test.camdl" src with
  | Ok m -> m
  | Error msg -> Alcotest.failf "expected compile to succeed, got:\n%s" msg

let compile_err_code expected_code src =
  let out = Compiler.compile_outcome ~name:"test" ~filename:"test.camdl" src in
  let codes = List.filter_map (fun (d : Diagnostics.diagnostic) ->
    if d.severity = Diagnostics.Error then Some d.code else None) out.diagnostics in
  if not (List.mem expected_code codes) then
    Alcotest.failf "expected error code %s, got [%s]"
      expected_code (String.concat ", " codes)

let check_close ~tol label actual expected =
  if Float.abs (actual -. expected) > tol then
    Alcotest.failf "%s: got %.12g, expected %.12g (diff %.3e > %.3e)"
      label actual expected (Float.abs (actual -. expected)) tol

let test_three_coord_and_dependent_order () =
  let mk_model to_model_body = Printf.sprintf {|
time_unit = 'days
compartments { S, E, I, R }
parameters {
  d_E : duration
  d_I : duration
  R0  : positive
  N0  : count
}
reparameterizations {
  #' Generation interval, latent share, and R0/G
  generation_time_and_growth {
    replaces = [d_E, d_I, R0]
    coordinates {
      #' mean intrinsic generation interval
      G : duration
      f : probability
      r : rate
    }
    to_model {
      %s
    }
    from_model {
      f = d_E / G
      r = R0 / G
      G = d_E + 0.625 * d_I
    }
  }
}
transitions {
  inf : S --> I @ (R0 / d_I) * S * I / N0
  rec : I --> R @ I / d_I
}
init { S = N0 - 1  E = 0  I = 1  R = 0 }
simulate { from = 0 'days  to = 10 'days }
|} to_model_body in
  let m_direct = compile_ok (mk_model "d_E = G * f\nd_I = G * (1 - f) / 0.625\nR0 = r * G") in
  let m_dep1   = compile_ok (mk_model "d_I = (G - d_E) / 0.625\nd_E = G * f\nR0 = r * G") in
  let m_dep2   = compile_ok (mk_model "d_E = G * f\nd_I = (G - d_E) / 0.625\nR0 = r * G") in
  let rp_d  = List.hd m_direct.reparameterizations in
  let rp_1  = List.hd m_dep1.reparameterizations in
  let rp_2  = List.hd m_dep2.reparameterizations in
  (* Structural zeros in columns 2 (row 0,1) and 1 (row 2). *)
  let check_structural_zeros rp =
    Alcotest.(check bool) "J[0][2] = MZero" true (List.nth (List.nth rp.rp_jacobian 0) 2 = MZero);
    Alcotest.(check bool) "J[1][2] = MZero" true (List.nth (List.nth rp.rp_jacobian 1) 2 = MZero);
    Alcotest.(check bool) "J[2][1] = MZero" true (List.nth (List.nth rp.rp_jacobian 2) 1 = MZero)
  in
  check_structural_zeros rp_d;
  check_structural_zeros rp_1;
  check_structural_zeros rp_2;
  (* Check entry-by-entry equality at (G=11.625, f=68/93, r=15/11.625) across all three forms! *)
  let g = 11.625 and f = 68.0 /. 93.0 and r = 15.0 /. 11.625 and c = 0.625 in
  let q = [| g; f; r |] in
  let expected = [
    [ f; g; 0.0 ];
    [ (1.0 -. f) /. c; -. g /. c; 0.0 ];
    [ r; 0.0; g ];
  ] in
  List.iter (fun (label, rp) ->
    let got = eval_jac [] q rp in
    List.iteri (fun i row ->
      List.iteri (fun j v ->
        let exp_v = List.nth (List.nth expected i) j in
        check_close ~tol:1e-12 (Printf.sprintf "%s J[%d][%d]" label i j) v exp_v
      ) row
    ) got
  ) [("direct", rp_d); ("dep_first", rp_1); ("dep_second", rp_2)];
  (* Check second derivatives on 3-coord fixture (all three forms agree with
     exact closed forms: d^2(d_E)/(dG df) = 1, d^2(d_I)/(dG df) = -1/c,
     d^2(R0)/(dG dr) = 1, all others structurally zero). *)
  List.iter (fun (label, rp) ->
    let sds = eval_second_derivs [] q rp in
    let get r a b = Option.value ~default:0.0 (Hashtbl.find_opt sds (r, a, b)) in
    check_close ~tol:1e-12 (label ^ " d2(d_E)/dGdf") (get 0 0 1) 1.0;
    check_close ~tol:1e-12 (label ^ " d2(d_I)/dGdf") (get 1 0 1) (-1.0 /. c);
    check_close ~tol:1e-12 (label ^ " d2(R0)/dGdr") (get 2 0 2) 1.0;
    check_close ~tol:1e-12 (label ^ " d2(d_E)/dG2")  (get 0 0 0) 0.0;
    check_close ~tol:1e-12 (label ^ " d2(R0)/df2")   (get 2 1 1) 0.0
  ) [("direct", rp_d); ("dep_first", rp_1); ("dep_second", rp_2)];
  (* Check doc_index carries both map doc and coordinate doc *)
  Alcotest.(check bool) "map doc present" true
    (List.mem_assoc "generation_time_and_growth" m_direct.doc_index.di_reparameterizations);
  Alcotest.(check bool) "coord doc present" true
    (List.mem_assoc "generation_time_and_growth.G" m_direct.doc_index.di_reparameterizations);
  (* IR JSON round-trip *)
  let j = Serde.envelope_to_json m_direct in
  match Serde.model_of_envelope_json j with
  | Ok m2 -> Alcotest.(check bool) "reparam round-trip equal" true
               (m2.reparameterizations = m_direct.reparameterizations)
  | Error e -> Alcotest.failf "round-trip failed: %s" e

let test_response_and_measles_and_constants () =
  let src = {|
time_unit = 'days
compartments { S, E, I, R }
let days_per_yr : positive = 365.25
parameters {
  gain     : positive
  exposure : positive
  sigma    : positive in [14.45, 205]
  gamma    : positive in [8, 1120]
  N0       : count
}
reparameterizations {
  response {
    replaces = [gain, exposure]
    coordinates {
      product : positive
      ratio   : positive
    }
    to_model {
      gain     = sqrt(product * ratio)
      exposure = sqrt(product / ratio)
    }
    from_model {
      product = gain * exposure
      ratio   = gain / exposure
    }
  }
}
reparameterizations {
  total_and_share {
    replaces = [sigma, gamma]
    coordinates {
      total : positive
      share : probability
    }
    to_model {
      sigma = days_per_yr / (total * share)
      gamma = days_per_yr / (total * (1 - share))
    }
    from_model {
      total = days_per_yr / sigma + days_per_yr / gamma
      share = (days_per_yr / sigma) / total
    }
  }
}
transitions {
  inf : S --> E @ (gain * exposure) * S * I / N0
  pro : E --> I @ (sigma / days_per_yr) * E
  rec : I --> R @ (gamma / days_per_yr) * I
}
init { S = N0 - 1  E = 0  I = 1  R = 0 }
simulate { from = 0 'days  to = 10 'days }
|} in
  let m = compile_ok src in
  Alcotest.(check int) "two joined maps" 2 (List.length m.reparameterizations);
  let consts = [("days_per_yr", 365.25)] in
  let rp_resp = List.nth m.reparameterizations 0 in
  let p = 6.0 and r = 1.5 in
  let j_resp = eval_jac consts [| p; r |] rp_resp in
  let det_resp =
    (List.nth (List.nth j_resp 0) 0 *. List.nth (List.nth j_resp 1) 1)
    -. (List.nth (List.nth j_resp 0) 1 *. List.nth (List.nth j_resp 1) 0)
  in
  check_close ~tol:1e-12 "response |det J|" (Float.abs det_resp) (1.0 /. (2.0 *. r));
  let rp_meas = List.nth m.reparameterizations 1 in
  let tot = 13.0 and sh = 0.6 in
  let sig_v = 365.25 /. (tot *. sh) and gam_v = 365.25 /. (tot *. (1.0 -. sh)) in
  let j_meas = eval_jac consts [| tot; sh |] rp_meas in
  let det_meas =
    (List.nth (List.nth j_meas 0) 0 *. List.nth (List.nth j_meas 1) 1)
    -. (List.nth (List.nth j_meas 0) 1 *. List.nth (List.nth j_meas 1) 0)
  in
  let exp_det = tot *. sig_v *. sig_v *. gam_v *. gam_v /. (365.25 *. 365.25) in
  check_close ~tol:1e-9 "measles |det J|" (Float.abs det_meas) exp_det;
  (* Verify measles second derivatives against central finite differences of J. *)
  let sds_meas = eval_second_derivs consts [| tot; sh |] rp_meas in
  let h = 1e-6 in
  for wrt = 0 to 1 do
    let qp = [| tot; sh |] and qm = [| tot; sh |] in
    qp.(wrt) <- qp.(wrt) +. h;
    qm.(wrt) <- qm.(wrt) -. h;
    let jp = eval_jac consts qp rp_meas and jm = eval_jac consts qm rp_meas in
    for row = 0 to 1 do
      for col = 0 to 1 do
        let fd = (List.nth (List.nth jp row) col -. List.nth (List.nth jm row) col) /. (2.0 *. h) in
        let sym = Option.value ~default:0.0 (Hashtbl.find_opt sds_meas (row, col, wrt)) in
        check_close ~tol:(1e-5 *. (1.0 +. Float.abs fd))
          (Printf.sprintf "measles d2[%d][%d][%d]" row col wrt) sym fd
      done
    done
  done

let test_dependent_chain_sharing_and_second_derivs () =
  (* 6-deep nonlinear dependent output chain where every output references the
     previous output twice; without DAG sharing this blows up to ~24 MB JSON. *)
  let src = {|
time_unit = 'days
compartments { S, I }
parameters {
  p1 : positive
  p2 : positive
  p3 : positive
  p4 : positive
  p5 : positive
  p6 : positive
}
reparameterizations {
  chain6 {
    replaces = [p1, p2, p3, p4, p5, p6]
    coordinates {
      q1 : positive
      q2 : positive
      q3 : positive
      q4 : positive
      q5 : positive
      q6 : positive
    }
    to_model {
      p1 = q1 + 0.1
      p2 = p1 * p1 + 0.5 * p1 + q2
      p3 = p2 * p2 + 0.5 * p2 + q3
      p4 = p3 * p3 + 0.5 * p3 + q4
      p5 = p4 * p4 + 0.5 * p4 + q5
      p6 = p5 * p5 + 0.5 * p5 + q6
    }
    from_model {
      q1 = p1 - 0.1
      q2 = p2 - p1 * p1 - 0.5 * p1
      q3 = p3 - p2 * p2 - 0.5 * p2
      q4 = p4 - p3 * p3 - 0.5 * p3
      q5 = p5 - p4 * p4 - 0.5 * p4
      q6 = p6 - p5 * p5 - 0.5 * p5
    }
  }
}
transitions {
  inf : S --> I @ (p1 + p2 + p3 + p4 + p5 + p6) * S / (100 'days)
}
init { S = 100  I = 0 }
simulate { from = 0 'days  to = 1 'days }
|} in
  let m = compile_ok src in
  let rp = List.hd m.reparameterizations in
  let json_str = Yojson.Safe.to_string (Serde.reparameterization_to_json rp) in
  Alcotest.(check bool)
    (Printf.sprintf "chain6 JSON stays compact (%d bytes < 60000)" (String.length json_str))
    true (String.length json_str < 60000);
  Alcotest.(check bool) "chain6 uses shared subexpressions" true (rp.rp_to_model_shared <> []);
  let q = [| 0.3; 0.2; 0.15; 0.1; 0.08; 0.05 |] in
  let eval_to_model qv =
    let sh = eval_shared [] qv rp.rp_to_model_shared in
    Array.of_list (List.map (eval_map_expr [] qv sh) rp.rp_to_model)
  in
  let j_sym = eval_jac [] q rp in
  let sds = eval_second_derivs [] q rp in
  let h = 1e-6 in
  for col = 0 to 5 do
    let qp = Array.copy q and qm = Array.copy q in
    qp.(col) <- qp.(col) +. h;
    qm.(col) <- qm.(col) -. h;
    let tp = eval_to_model qp and tm = eval_to_model qm in
    let jp = eval_jac [] qp rp and jm = eval_jac [] qm rp in
    for row = 0 to 5 do
      let fd_j = (tp.(row) -. tm.(row)) /. (2.0 *. h) in
      let sym_j = List.nth (List.nth j_sym row) col in
      check_close ~tol:(1e-5 *. (1.0 +. Float.abs fd_j))
        (Printf.sprintf "chain6 J[%d][%d]" row col) sym_j fd_j;
      for c2 = 0 to 5 do
        let fd_h = (List.nth (List.nth jp row) c2 -. List.nth (List.nth jm row) c2) /. (2.0 *. h) in
        let sym_h = Option.value ~default:0.0 (Hashtbl.find_opt sds (row, c2, col)) in
        check_close ~tol:(1e-4 *. (1.0 +. Float.abs fd_h))
          (Printf.sprintf "chain6 H[%d][%d][%d]" row c2 col) sym_h fd_h
      done
    done
  done;
  (* Check malformed second_derivatives fails loudly in Serde instead of returning [] *)
  let bad_json =
    match Serde.reparameterization_to_json rp with
    | `Assoc kvs ->
      `Assoc (List.map (fun (k, v) -> if k = "second_derivatives" then (k, `Int 42) else (k, v)) kvs)
    | _ -> failwith "expected object"
  in
  let raised =
    try ignore (Serde.reparameterization_of_json bad_json); false
    with _ -> true
  in
  Alcotest.(check bool) "malformed second_derivatives rejected by Serde" true raised

let test_unit_literal_in_map_and_inspect_dims () =
  (* Map uses a unit literal `1 'years` dividing a `duration` to produce
     dimensionless per-year rates (`positive`). `inspect --dims` must pass
     `reparam_dim_sites` to Dimcheck so `1 'years` keeps its T dimension. *)
  let src = {|
time_unit = 'days
compartments { S, I }
parameters {
  sigma : positive
  gamma : positive
}
reparameterizations {
  scaled {
    replaces = [sigma, gamma]
    coordinates {
      total : duration
      share : probability
    }
    to_model {
      sigma = 1 'years / (total * share)
      gamma = 1 'years / (total * (1 - share))
    }
    from_model {
      total = 1 'years / sigma + 1 'years / gamma
      share = (1 'years / sigma) / total
    }
  }
}
transitions {
  a : S --> I @ (sigma / (1 'years)) * S
  b : I --> S @ (gamma / (1 'years)) * I
}
init { S = 10  I = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  match Compiler.compile_detail_result ~name:"u" ~filename:"u.camdl" src with
  | Error msg -> Alcotest.failf "expected compile_detail_result ok, got %s" msg
  | Ok detail ->
    let reparam_sites =
      if detail.ctx.Expander.reparam_dim_sites = [] then None
      else Some detail.ctx.Expander.reparam_dim_sites
    in
    let dc =
      Dimcheck.check_model ~prior_args:(Expander.prior_sources detail.ctx)
        ~constant_dims:(Expander.constant_dims detail.ctx)
        ~table_dims:(Expander.table_unit_dims detail.ctx)
        ~typed_lets:(Expander.typed_let_uses detail.ctx)
        ?reparam_sites
        ~transition_sources:(Expander.lowered_sources detail.ctx) detail.model
    in
    let errs = List.filter (fun (d : Dimcheck.diagnostic) -> d.severity = Dimcheck.Error) dc.diagnostics in
    Alcotest.(check int) "no dimcheck errors with unit literal in map" 0 (List.length errs);
    let buf = Buffer.create 256 in
    let ppf = Format.formatter_of_buffer buf in
    Inspect.run_dims ppf detail.model detail.ctx;
    Format.pp_print_flush ppf ();
    let out = Buffer.contents buf in
    Alcotest.(check bool) "inspect --dims succeeds without error" true (String.length out > 0)

let test_diagnostics () =
  let base extra = Printf.sprintf {|
time_unit = 'days
compartments { S, I, R }
parameters {
  d_E : duration
  d_I : duration
  N0  : count
}
%s
transitions {
  inf : S --> I @ I / d_E
  rec : I --> R @ I / d_I
}
init { S = N0 - 1  I = 1  R = 0 }
simulate { from = 0 'days  to = 10 'days }
|} extra in
  (* E130: reserved keyword used as parameter name *)
  compile_err_code "E130" {|
time_unit = 'days
compartments { S, I }
parameters { replaces : rate }
transitions { inf : S --> I @ replaces * S }
init { S = 10  I = 0 }
simulate { from = 0 'days  to = 1 'days }
|};
  (* E131: missing from_model *)
  compile_err_code "E131" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { s : duration  f : probability }
    to_model { d_E = s * f  d_I = s * (1 - f) }
  }
}
|});
  (* E530: unknown target *)
  compile_err_code "E530" (base {|
reparameterizations {
  bad {
    replaces = [d_E, nope]
    coordinates { s : duration  f : probability }
    to_model { d_E = s * f  nope = s * (1 - f) }
    from_model { s = d_E + nope  f = d_E / s }
  }
}
|});
  (* E530: indexed parameter family target *)
  compile_err_code "E530" {|
time_unit = 'days
dimensions { age = [y, o] }
compartments { S, I }
stratify(by = age)
parameters { d[age] : duration  d_I : duration }
reparameterizations {
  bad {
    replaces = [d, d_I]
    coordinates { s : duration  f : probability }
    to_model { d = s * f  d_I = s * (1 - f) }
    from_model { s = d + d_I  f = d / s }
  }
}
transitions { rec[a in age] : S[a] --> I[a] @ S[a] / d[a] + S[a] / d_I }
init { S[a in age] = 10  I[a in age] = 0 }
simulate { from = 0 'days  to = 1 'days }
|};
  (* E531: map name collides with parameter *)
  compile_err_code "E531" (base {|
reparameterizations {
  d_E {
    replaces = [d_E, d_I]
    coordinates { s : duration  f : probability }
    to_model { d_E = s * f  d_I = s * (1 - f) }
    from_model { s = d_E + d_I  f = d_E / s }
  }
}
|});
  (* E278: coordinate shadows compartment S *)
  compile_err_code "E278" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { S : duration  f : probability }
    to_model { d_E = S * f  d_I = S * (1 - f) }
    from_model { S = d_E + d_I  f = d_E / S }
  }
}
|});
  (* E532: non-square *)
  compile_err_code "E532" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { s : duration }
    to_model { d_E = s  d_I = s }
    from_model { s = d_E + d_I }
  }
}
|});
  (* E533: missing output *)
  compile_err_code "E533" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { s : duration  f : probability }
    to_model { d_E = s * f }
    from_model { s = d_E + d_I  f = d_E / s }
  }
}
|});
  (* E534: dependency cycle *)
  compile_err_code "E534" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { s : duration  f : probability }
    to_model { d_E = d_I + s  d_I = d_E * f }
    from_model { s = d_E + d_I  f = d_E / s }
  }
}
|});
  (* E535: unlisted parameter N0 *)
  compile_err_code "E535" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { s : duration  f : probability }
    to_model { d_E = s * f + N0  d_I = s * (1 - f) }
    from_model { s = d_E + d_I  f = d_E / s }
  }
}
|});
  (* E535: non-smooth abs() *)
  compile_err_code "E535" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { s : duration  f : probability }
    to_model { d_E = abs(s * f)  d_I = s * (1 - f) }
    from_model { s = d_E + d_I  f = d_E / s }
  }
}
|});
  (* E397: dimensional mismatch (probability assigned to duration) *)
  compile_err_code "E397" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { s : probability  f : probability }
    to_model { d_E = s * f  d_I = s * (1 - f) }
    from_model { s = d_E + d_I  f = d_E / s }
  }
}
|});
  (* Syntax error inside reparameterizations block reports E001 and not E130 *)
  compile_err_code "E001" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { s : duration  f : probability
    to_model { d_E = s * f  d_I = s * (1 - f) }
    from_model { s = d_E + d_I  f = d_E / s }
  }
}
|});
  (* E278: coordinate named `t` is refused *)
  compile_err_code "E278" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { t : duration  f : probability }
    to_model { d_E = t * f  d_I = t * (1 - f) }
    from_model { t = d_E + d_I  f = d_E / t }
  }
}
|});
  (* E530: count target refused *)
  compile_err_code "E530" (base {|
reparameterizations {
  bad {
    replaces = [N0, d_I]
    coordinates { a : positive  b : duration }
    to_model { N0 = a  d_I = b }
    from_model { a = N0  b = d_I }
  }
}
|});
  (* E531: count coordinate refused *)
  compile_err_code "E531" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { a : count  b : duration }
    to_model { d_E = b  d_I = b }
    from_model { a = 1  b = d_E }
  }
}
|});
  (* E531: instant coordinate refused *)
  compile_err_code "E531" (base {|
reparameterizations {
  bad {
    replaces = [d_E, d_I]
    coordinates { a : instant  b : duration }
    to_model { d_E = b  d_I = b }
    from_model { a = 1  b = d_E }
  }
}
|})

let () =
  Alcotest.run "reparameterizations" [
    "compile_and_autodiff", [
      Alcotest.test_case "3-coord and dependent output order" `Quick test_three_coord_and_dependent_order;
      Alcotest.test_case "response and measles maps with typed const" `Quick test_response_and_measles_and_constants;
      Alcotest.test_case "dependent chain DAG sharing and second derivatives" `Quick test_dependent_chain_sharing_and_second_derivs;
      Alcotest.test_case "unit literals and inspect --dims" `Quick test_unit_literal_in_map_and_inspect_dims;
    ];
    "diagnostics", [
      Alcotest.test_case "all reparameterization diagnostic codes" `Quick test_diagnostics;
    ];
  ]
