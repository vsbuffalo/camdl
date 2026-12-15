//! End-to-end OCaml -> IR 0.55 -> Rust ParameterPlan Jacobian, determinant,
//! determinant-gradient, full pullback, and runtime-validation oracle tests.
//!
//! Covers §§4, 6, 7, and 8 (#3, #4, #5) of
//! `docs/dev/proposals/2026-12-14-fit-parameterizations.md`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;

use sim::inference::parameter_plan::{DecodeOutcome, ParameterPlan, PlanCapabilities};
use sim::inference::reparam::{lu_factor, unit_free_rcond, CompiledJointMap, CompiledMapExpr};
use sim::inference::types::{EstimatedParam, Transform};

fn camdlc_bin() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("repo root");
    let local = repo_root.join("ocaml/_build/default/bin/camdlc.exe");
    assert!(
        local.exists(),
        "OCaml compiler binary missing at {} — run `make build-ocaml`",
        local.display()
    );
    local
}

fn compile_camdl(src: &str) -> ir::Model {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "camdl_reparam_test_{}_{n}.camdl",
        std::process::id()
    ));
    std::fs::write(&path, src).expect("write model");
    let out = Command::new(camdlc_bin())
        .arg(&path)
        .output()
        .expect("spawn camdlc");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "camdlc failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let json = String::from_utf8(out.stdout).expect("utf8 IR JSON");
    let model = ir::from_str(&json).expect("ir::from_str");
    if let Err(errs) = ir::validate::validate(&model) {
        panic!("ir::validate failed: {errs:?}");
    }
    model
}

fn estimated_from_model(
    model: &ir::Model,
    starts: &[(&str, f64)],
) -> (Vec<EstimatedParam>, Vec<f64>) {
    let start_map: HashMap<&str, f64> = starts.iter().copied().collect();
    let mut full_model = vec![0.0; model.parameters.len()];
    let mut estimated = Vec::new();
    for (idx, p) in model.parameters.iter().enumerate() {
        if let Some(&val) = start_map.get(p.name.as_str()) {
            full_model[idx] = val;
            let (lo, hi) = p
                .value
                .bounds()
                .unwrap_or_else(|| {
                    sim::inference::reparam::kind_domain(
                        p.param_kind.unwrap_or(ir::parameter::ParamKind::Real),
                    )
                });
            estimated.push(EstimatedParam {
                name: p.name.clone(),
                index: idx,
                initial: val,
                transform: Transform::for_domain(lo, hi, false).unwrap(),
            });
        } else {
            full_model[idx] = p.value.resolved_value().unwrap_or(1000.0);
        }
    }
    (estimated, full_model)
}

/// Finite-difference verification of `ParameterPlan::pullback` against a
/// smooth test objective `f(theta) = sum_i w_i * (theta_i - c_i)^2 + sum_i u_i * ln(theta_i.abs() + 1)`
/// plus (when `bayesian == true`) the exact `log_det_constraint + log_det_joint`!
fn assert_pullback_matches_fd(
    plan: &ParameterPlan,
    base_model: &[f64],
    free_slots: &[usize],
    z: &[f64],
    bayesian: bool,
    tol: f64,
    label: &str,
) {
    let n_free = free_slots.len();
    let weights: Vec<f64> = (0..n_free).map(|i| 0.37 * ((i + 1) as f64) - 0.19).collect();
    let centers: Vec<f64> = (0..n_free).map(|i| 1.1 + 0.43 * (i as f64)).collect();
    let log_w: Vec<f64> = (0..n_free).map(|i| -0.25 + 0.17 * (i as f64)).collect();

    let eval_h = |z_in: &[f64]| -> (f64, Vec<f64>) {
        let mut m = base_model.to_vec();
        let mp = match plan.decode_checked(z_in, &mut m).expect("decode_checked") {
            DecodeOutcome::Valid(mp) => mp,
            other => panic!("{label}: unexpected decode outcome {other:?} at z={z_in:?}"),
        };
        let mut val = if bayesian { mp.log_det() } else { 0.0 };
        let mut grad_theta = vec![0.0; n_free];
        for (fi, &mslot) in free_slots.iter().enumerate() {
            let th = m[mslot];
            let d = th - centers[fi];
            val += weights[fi] * 0.5 * d * d + log_w[fi] * (th * th + 1.0).ln();
            grad_theta[fi] = weights[fi] * d + log_w[fi] * (2.0 * th) / (th * th + 1.0);
        }
        (val, grad_theta)
    };

    let (_, grad_theta) = eval_h(z);
    let analytic = plan.pullback(z, &grad_theta, bayesian).expect("pullback");

    let h = 1e-6;
    for j in 0..z.len() {
        let mut zp = z.to_vec();
        let mut zm = z.to_vec();
        zp[j] += h;
        zm[j] -= h;
        let (hp, _) = eval_h(&zp);
        let (hm, _) = eval_h(&zm);
        let fd = (hp - hm) / (2.0 * h);
        let diff = (analytic[j] - fd).abs();
        let scale = analytic[j].abs().max(fd.abs()).max(1.0);
        assert!(
            diff <= tol * scale,
            "{label} (bayesian={bayesian}) grad_z[{j}] mismatch: analytic={:.12e}, fd={:.12e}, diff={:.3e}",
            analytic[j],
            fd,
            diff
        );
    }
}

#[test]
fn duration_maps_and_dependent_output_match_closed_forms_and_oracles() {
    let src = r#"
time_unit = 'days
compartments { S, E, I, R }
parameters {
  d_E : duration
  d_I : duration
  N0  : count
}
reparameterizations {
  total_and_share {
    replaces = [d_E, d_I]
    coordinates {
      total : duration
      share : probability
    }
    to_model {
      d_E = total * share
      d_I = total * (1 - share)
    }
    from_model {
      total = d_E + d_I
      share = d_E / (d_E + d_I)
    }
  }
  generation_time {
    replaces = [d_E, d_I]
    coordinates {
      G : duration
      f : probability
    }
    to_model {
      d_E = G * f
      d_I = G * (1 - f) / 0.625
    }
    from_model {
      G = d_E + 0.625 * d_I
      f = d_E / G
    }
  }
  generation_time_dep_first {
    replaces = [d_E, d_I]
    coordinates {
      G : duration
      f : probability
    }
    to_model {
      d_I = (G - d_E) / 0.625
      d_E = G * f
    }
    from_model {
      f = d_E / G
      G = d_E + 0.625 * d_I
    }
  }
  generation_time_dep_second {
    replaces = [d_E, d_I]
    coordinates {
      G : duration
      f : probability
    }
    to_model {
      d_E = G * f
      d_I = (G - d_E) / 0.625
    }
    from_model {
      G = d_E + 0.625 * d_I
      f = d_E / G
    }
  }
}
transitions {
  inf : S --> E @ (2.0 / d_I) * S * I / N0
  pro : E --> I @ E / d_E
  rec : I --> R @ I / d_I
}
init { S = N0 - 1  E = 0  I = 1  R = 0 }
simulate { from = 0 'days  to = 10 'days }
"#;
    let model = compile_camdl(src);
    let (est, base_model) = estimated_from_model(&model, &[("d_E", 8.5), ("d_I", 5.0)]);
    let free_slots: Vec<usize> = est.iter().map(|e| e.index).collect();
    let consts = HashMap::new();

    // Check exact §7 point report on generation_time at (8.5, 5.0).
    let rp_gt = model.reparameterizations.iter().find(|r| r.name == "generation_time").unwrap();
    let c_gt = CompiledJointMap::compile(
        rp_gt,
        &consts,
        vec![ir::parameter::ParamKind::Duration, ir::parameter::ParamKind::Duration],
        vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
    )
    .unwrap();
    let rep = c_gt.eval_point_report(&[8.5, 5.0]).unwrap();
    assert!((rep.q[0] - 11.625).abs() < 1e-12);
    assert!((rep.q[1] - 68.0 / 93.0).abs() < 1e-12);
    assert_eq!(rep.det_sign, -1);
    assert!((rep.log_abs_det_joint - 18.6_f64.ln()).abs() < 1e-12);
    assert!((rep.log_abs_det_combined - 42.5_f64.ln()).abs() < 1e-12);

    // Check entry-by-entry Jacobian equality between direct and both dependent line orders.
    let rp_dep1 = model.reparameterizations.iter().find(|r| r.name == "generation_time_dep_first").unwrap();
    let rp_dep2 = model.reparameterizations.iter().find(|r| r.name == "generation_time_dep_second").unwrap();
    let c_dep1 = CompiledJointMap::compile(
        rp_dep1,
        &consts,
        vec![ir::parameter::ParamKind::Duration, ir::parameter::ParamKind::Duration],
        vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
    )
    .unwrap();
    let c_dep2 = CompiledJointMap::compile(
        rp_dep2,
        &consts,
        vec![ir::parameter::ParamKind::Duration, ir::parameter::ParamKind::Duration],
        vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
    )
    .unwrap();
    for &(g, f) in &[(11.625, 68.0 / 93.0), (2.5, 0.15), (40.0, 0.85)] {
        let mut j0 = vec![0.0; 4];
        let mut j1 = vec![0.0; 4];
        let mut j2 = vec![0.0; 4];
        c_gt.eval_jacobian(&[g, f], &mut j0);
        c_dep1.eval_jacobian(&[g, f], &mut j1);
        c_dep2.eval_jacobian(&[g, f], &mut j2);
        for idx in 0..4 {
            assert!((j0[idx] - j1[idx]).abs() < 1e-12, "dep_first J[{idx}] differs");
            assert!((j0[idx] - j2[idx]).abs() < 1e-12, "dep_second J[{idx}] differs");
        }
    }

    // Closed-form §6 oracle for pullback on generation_time:
    // dh/du = d_E * a_E + d_I * a_I + 2
    // dh/dv = G * f * (1 - f) * (a_E - a_I / c) + 1 - 2 * f
    let plan_gt = ParameterPlan::build(&est, &model, &["generation_time".into()], PlanCapabilities::GRADIENT_SAMPLER).unwrap();
    for &(d_e, d_i) in &[(8.5, 5.0), (2.0, 12.0), (0.5, 0.7), (30.0, 4.0)] {
        let mut m = base_model.clone();
        m[est[0].index] = d_e;
        m[est[1].index] = d_i;
        let z = plan_gt.encode(&m);
        let mut decoded = base_model.clone();
        let mp = match plan_gt.decode_checked(&z, &mut decoded).unwrap() {
            DecodeOutcome::Valid(mp) => mp,
            _ => panic!("expected valid"),
        };
        // Combined correction identity: log(G/c) + log(G) + log(f) + log(1-f) == log(d_E) + log(d_I)
        assert!(
            (mp.log_det() - (d_e.ln() + d_i.ln())).abs() < 1e-12,
            "combined log-det identity failed"
        );
        let a_e = -1.73;
        let a_i = 2.41;
        let grad_z = plan_gt.pullback(&z, &[a_e, a_i], true).unwrap();
        let c = 0.625;
        let g = d_e + c * d_i;
        let f = d_e / g;
        let expected_u = d_e * a_e + d_i * a_i + 2.0;
        let expected_v = g * f * (1.0 - f) * (a_e - a_i / c) + 1.0 - 2.0 * f;
        assert!((grad_z[0] - expected_u).abs() < 1e-11, "dh/du mismatch");
        assert!((grad_z[1] - expected_v).abs() < 1e-11, "dh/dv mismatch");
        assert_pullback_matches_fd(&plan_gt, &base_model, &free_slots, &z, true, 1e-6, "generation_time");
        assert_pullback_matches_fd(&plan_gt, &base_model, &free_slots, &z, false, 1e-6, "generation_time");
    }

    // Also test total_and_share and both dependent maps through ParameterPlan::build + FD pullback.
    for map_name in ["total_and_share", "generation_time_dep_first", "generation_time_dep_second"] {
        let plan = ParameterPlan::build(&est, &model, &[map_name.into()], PlanCapabilities::GRADIENT_SAMPLER).unwrap();
        let z = plan.encode(&base_model);
        assert_pullback_matches_fd(&plan, &base_model, &free_slots, &z, true, 1e-6, map_name);
        assert_pullback_matches_fd(&plan, &base_model, &free_slots, &z, false, 1e-6, map_name);
    }

    // Mutation test (§6 line 489): a partial-only differentiator emitting row (1/c, 0)
    // has the SAME determinant (-G/c) but MUST fail entry-by-entry finite-difference validation!
    let mut bad_partial = c_dep1.clone();
    bad_partial.jacobian[2] = sim::inference::reparam::CompiledDerivative::Expr(CompiledMapExpr::Const(1.0 / 0.625));
    bad_partial.jacobian[3] = sim::inference::reparam::CompiledDerivative::Zero;
    let mut j_bad = vec![0.0; 4];
    bad_partial.eval_jacobian(&[11.625, 68.0 / 93.0], &mut j_bad);
    let lu_bad = lu_factor(2, &j_bad).unwrap();
    // Wait: partial-only row (1/c, 0) actually gives det = f*0 - G*(1/c) = -G/c — SAME determinant!
    assert!((lu_bad.log_abs_det - 18.6_f64.ln()).abs() < 1e-12);
    assert_eq!(lu_bad.det_sign, -1);
    let err = bad_partial.validate_runtime(&[]).expect_err("partial-only Jacobian must fail FD check");
    assert!(
        err.message.contains("Jacobian mismatch"),
        "expected Jacobian mismatch, got: {}",
        err.message
    );
}

#[test]
fn three_coord_fixture_closed_form_and_gradient_oracles() {
    let src = r#"
time_unit = 'days
compartments { S, E, I, R }
parameters {
  d_E : duration
  d_I : duration
  R0  : positive
  N0  : count
}
reparameterizations {
  generation_time_and_growth {
    replaces = [d_E, d_I, R0]
    coordinates {
      G : duration
      f : probability
      r : rate
    }
    to_model {
      d_E = G * f
      d_I = G * (1 - f) / 0.625
      R0  = r * G
    }
    from_model {
      G = d_E + 0.625 * d_I
      f = d_E / G
      r = R0 / G
    }
  }
}
transitions {
  inf : S --> E @ (R0 / d_I) * S * I / N0
  pro : E --> I @ E / d_E
  rec : I --> R @ I / d_I
}
init { S = N0 - 1  E = 0  I = 1  R = 0 }
simulate { from = 0 'days  to = 10 'days }
"#;
    let model = compile_camdl(src);
    let (est, base_model) = estimated_from_model(&model, &[("d_E", 8.5), ("d_I", 5.0), ("R0", 15.0)]);
    let free_slots: Vec<usize> = est.iter().map(|e| e.index).collect();
    let plan = ParameterPlan::build(&est, &model, &["generation_time_and_growth".into()], PlanCapabilities::GRADIENT_SAMPLER).unwrap();

    let rp = &model.reparameterizations[0];
    let consts = HashMap::new();
    let cmap = CompiledJointMap::compile(
        rp,
        &consts,
        vec![
            ir::parameter::ParamKind::Duration,
            ir::parameter::ParamKind::Duration,
            ir::parameter::ParamKind::Positive,
        ],
        vec![(0.0, f64::INFINITY); 3],
    )
    .unwrap();
    let rep = cmap.eval_point_report(&[8.5, 5.0, 15.0]).unwrap();
    assert!((rep.q[0] - 11.625).abs() < 1e-12);
    assert!((rep.q[1] - 68.0 / 93.0).abs() < 1e-12);
    assert!((rep.q[2] - 15.0 / 11.625).abs() < 1e-12);
    assert_eq!(rep.det_sign, -1);
    assert!((rep.log_abs_det_joint - 216.225_f64.ln()).abs() < 1e-12);
    assert!((rep.log_abs_det_combined - 637.5_f64.ln()).abs() < 1e-12);

    // Check r_det == (2/G, 0, 0) explicitly.
    let lu = lu_factor(3, &rep.jacobian).unwrap();
    let w = lu.solve_transpose_identity();
    // Verify J^T * W == I
    for i in 0..3 {
        for j in 0..3 {
            let mut dot = 0.0;
            for l in 0..3 {
                dot += rep.jacobian[l * 3 + i] * w[l * 3 + j];
            }
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((dot - exp).abs() < 1e-12, "J^T W [{i},{j}] = {dot} != {exp}");
        }
    }
    let r_det = cmap.determinant_grad(&rep.q, &w).unwrap();
    assert!((r_det[0] - 2.0 / 11.625).abs() < 1e-12);
    assert!(r_det[1].abs() < 1e-12);
    assert!(r_det[2].abs() < 1e-12);

    let z = plan.encode(&base_model);
    assert_pullback_matches_fd(&plan, &base_model, &free_slots, &z, true, 1e-6, "3-coord");
    assert_pullback_matches_fd(&plan, &base_model, &free_slots, &z, false, 1e-6, "3-coord");
}

#[test]
fn response_measles_transcendental_and_four_dim_jacobians() {
    let src = r#"
time_unit = 'days
compartments { S, E, I, R }
let days_per_yr : positive = 365.25
parameters {
  gain     : positive
  exposure : positive
  sigma    : positive in [14.45, 205]
  gamma    : positive in [8, 1120]
  a        : positive
  b        : positive
  c1       : positive
  c2       : positive
  c3       : positive
  c4       : positive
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
  measles_total_share {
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
  hyperbolic_exp {
    replaces = [a, b]
    coordinates {
      u : positive
      v : positive
    }
    to_model {
      a = u ^ 2
      b = v * exp(tanh(u))
    }
    from_model {
      u = sqrt(a)
      v = b * exp(-tanh(u))
    }
  }
  four_coord_chain {
    replaces = [c1, c2, c3, c4]
    coordinates {
      s  : positive
      p1 : probability
      p2 : probability
      p3 : probability
    }
    to_model {
      c1 = s * p1
      c2 = s * (1 - p1) * p2
      c3 = s * (1 - p1) * (1 - p2) * p3
      c4 = s * (1 - p1) * (1 - p2) * (1 - p3)
    }
    from_model {
      s  = c1 + c2 + c3 + c4
      p1 = c1 / s
      p2 = c2 / (c2 + c3 + c4)
      p3 = c3 / (c3 + c4)
    }
  }
}
transitions {
  inf : S --> E @ ((gain * exposure + a + b + c1 + c2 + c3 + c4) * 1 'per_day) * S * I / N0
  pro : E --> I @ ((sigma / days_per_yr) * 1 'per_day) * E
  rec : I --> R @ ((gamma / days_per_yr) * 1 'per_day) * I
}
init { S = N0 - 1  E = 0  I = 1  R = 0 }
simulate { from = 0 'days  to = 10 'days }
"#;
    let model = compile_camdl(src);
    let (est, base_model) = estimated_from_model(
        &model,
        &[
            ("gain", 3.0),
            ("exposure", 2.0),
            ("sigma", 45.0),
            ("gamma", 73.0),
            ("a", 2.25),
            ("b", 1.8),
            ("c1", 2.0),
            ("c2", 3.0),
            ("c3", 4.0),
            ("c4", 5.0),
        ],
    );
    let free_slots: Vec<usize> = est.iter().map(|e| e.index).collect();

    // Boxed measles targets: refused when allow_boxed_targets = false, accepted when true.
    let err = ParameterPlan::build(&est, &model, &["measles_total_share".into()], PlanCapabilities::LIKELIHOOD_ONLY)
        .expect_err("boxed measles map must be refused for non-rejection methods");
    assert!(err.contains("narrower"), "got: {err}");

    let all_caps = PlanCapabilities { allow_boxed_targets: true, require_second_derivs: true };
    let plan_all = ParameterPlan::build(
        &est,
        &model,
        &[
            "response".into(),
            "measles_total_share".into(),
            "hyperbolic_exp".into(),
            "four_coord_chain".into(),
        ],
        all_caps,
    )
    .expect("all four simultaneous blocks build cleanly");

    let z = plan_all.encode(&base_model);
    assert_pullback_matches_fd(&plan_all, &base_model, &free_slots, &z, true, 1e-5, "four-blocks");
    assert_pullback_matches_fd(&plan_all, &base_model, &free_slots, &z, false, 1e-5, "four-blocks");

    // Verify exact out-of-box rejection on measles_total_share when sigma < 14.45
    // (total = 100, share = 0.5 -> sigma = 7.305 < 14.45).
    let plan_measles = ParameterPlan::build(&est, &model, &["measles_total_share".into()], all_caps).unwrap();
    let mut z_oob = plan_measles.encode(&base_model);
    let tot_idx = plan_measles
        .active_names()
        .iter()
        .position(|n| n == "measles_total_share.total")
        .unwrap();
    let sh_idx = plan_measles
        .active_names()
        .iter()
        .position(|n| n == "measles_total_share.share")
        .unwrap();
    z_oob[tot_idx] = 100.0_f64.ln();
    z_oob[sh_idx] = 0.0; // share = 0.5 -> sigma = 7.305 < 14.45
    let mut m_tmp = base_model.clone();
    match plan_measles.decode_checked(&z_oob, &mut m_tmp).unwrap() {
        DecodeOutcome::OutOfBox { map_name, target_name, value, .. } => {
            assert_eq!(map_name, "measles_total_share");
            assert_eq!(target_name, "sigma");
            assert!(value < 14.45);
        }
        other => panic!("expected OutOfBox, got {other:?}"),
    }
}

#[test]
fn nonadjacent_targets_and_unit_free_conditioning() {
    let mk = |unit: &str| format!(r#"
time_unit = '{unit}
compartments {{ S, E, I, R }}
parameters {{
  R0  : positive in [1, 20]
  d_E : duration
  rho : probability
  d_I : duration
  N0  : count
}}
reparameterizations {{
  total_and_share {{
    replaces = [d_E, d_I]
    coordinates {{
      total : duration
      share : probability
    }}
    to_model {{
      d_E = total * share
      d_I = total * (1 - share)
    }}
    from_model {{
      total = d_E + d_I
      share = d_E / (d_E + d_I)
    }}
  }}
}}
transitions {{
  inf : S --> E @ (R0 / d_I) * S * I / N0
  pro : E --> I @ E / d_E
  rec : I --> R @ I / d_I
}}
init {{ S = N0 - 1  E = 0  I = 1  R = 0 }}
simulate {{ from = 0 '{unit}  to = 10 '{unit} }}
"#);
    let m_days = compile_camdl(&mk("days"));
    let m_years = compile_camdl(&mk("years"));

    // Nonadjacent targets: [R0, d_E, rho, d_I] -> active order must be [R0, total_and_share.total, total_and_share.share, rho]
    let (est_d, base_d) = estimated_from_model(
        &m_days,
        &[("R0", 4.0), ("d_E", 8.0), ("rho", 0.5), ("d_I", 5.0)],
    );
    let plan_d = ParameterPlan::build(&est_d, &m_days, &["total_and_share".into()], PlanCapabilities::GRADIENT_SAMPLER).unwrap();
    assert_eq!(
        plan_d.active_names(),
        vec!["R0", "total_and_share.total", "total_and_share.share", "rho"]
    );
    let z = plan_d.encode(&base_d);
    let mut decoded = base_d.clone();
    let mp = match plan_d.decode_checked(&z, &mut decoded).unwrap() {
        DecodeOutcome::Valid(mp) => mp,
        _ => panic!("valid"),
    };
    assert!((decoded[est_d[0].index] - 4.0).abs() < 1e-12);
    assert!((decoded[est_d[1].index] - 8.0).abs() < 1e-12);
    assert!((decoded[est_d[2].index] - 0.5).abs() < 1e-12);
    assert!((decoded[est_d[3].index] - 5.0).abs() < 1e-12);
    assert!(mp.log_det().is_finite());
    let free_slots: Vec<usize> = est_d.iter().map(|e| e.index).collect();
    assert_pullback_matches_fd(&plan_d, &base_d, &free_slots, &z, true, 1e-6, "nonadjacent");

    // Unit-free conditioning invariance: days vs years must yield identical rcond!
    let consts = HashMap::new();
    let cd = CompiledJointMap::compile(
        &m_days.reparameterizations[0],
        &consts,
        vec![ir::parameter::ParamKind::Duration; 2],
        vec![(0.0, f64::INFINITY); 2],
    )
    .unwrap();
    let cy = CompiledJointMap::compile(
        &m_years.reparameterizations[0],
        &consts,
        vec![ir::parameter::ParamKind::Duration; 2],
        vec![(0.0, f64::INFINITY); 2],
    )
    .unwrap();
    let r_days = cd.eval_point_report(&[8.0, 5.0]).unwrap();
    let r_years = cy.eval_point_report(&[8.0 / 365.25, 5.0 / 365.25]).unwrap();
    assert!(
        (r_days.unit_free_rcond - r_years.unit_free_rcond).abs() < 1e-12,
        "unit_free_rcond changed with units: days={} vs years={}",
        r_days.unit_free_rcond,
        r_years.unit_free_rcond
    );
    // Sanity-check unit_free_rcond directly under an arbitrary 1e6 target unit rescaling:
    // rescaling target 0 by 1e6 scales both J row 0 and T'_0(w_0) by 1e6, leaving S unchanged.
    let jac_a = [0.6, 10.0, 0.4, -10.0];
    let c_a = [10.0, 0.24];
    let t_a = [6.0, 4.0];
    let jac_b = [0.6 * 1e6, 10.0 * 1e6, 0.4, -10.0];
    let t_b = [6.0 * 1e6, 4.0];
    let rc_a = unit_free_rcond(2, &jac_a, &c_a, &t_a).unwrap();
    let rc_b = unit_free_rcond(2, &jac_b, &c_a, &t_b).unwrap();
    assert!((rc_a - rc_b).abs() < 1e-12, "rcond not unit-free: {rc_a} vs {rc_b}");
    assert!(r_days.fd_max_err < 1e-8, "eval_point_report fd_max_err = {}", r_days.fd_max_err);
}

#[test]
fn runtime_validation_and_plan_errors_catch_every_bad_map() {
    let src = r#"
time_unit = 'days
compartments { S, E, I, R }
parameters {
  x  : positive
  y  : positive
  u0 : real
  v0 : real
  N0 : count
}
reparameterizations {
  good_map {
    replaces = [x, y]
    coordinates { s : positive  f : probability }
    to_model   { x = s * f  y = s * (1 - f) }
    from_model { s = x + y  f = x / (x + y) }
  }
  overlap_map {
    replaces = [x, u0]
    coordinates { a1 : positive  a2 : real }
    to_model   { x = a1  u0 = a2 }
    from_model { a1 = x  a2 = u0 }
  }
  wrong_inverse {
    replaces = [x, y]
    coordinates { s : positive  f : probability }
    to_model   { x = s * f  y = s * (1 - f) }
    from_model { s = x + y  f = y / (x + y) }
  }
  singular_map {
    replaces = [u0, v0]
    coordinates { p : real  q : real }
    to_model   { u0 = p + q  v0 = 2 * (p + q) }
    from_model { p = u0  q = v0 - u0 }
  }
  half_support_inverse {
    replaces = [x, y]
    coordinates { s : positive  f : probability }
    to_model   { x = s * f  y = s * (1 - f) }
    from_model { s = x + y  f = (x / (x + y)) - 0.5 }
  }
  under_covering_map {
    replaces = [x, y]
    coordinates { s : positive  f : probability }
    to_model   { x = s * (0.5 * f)  y = s * (1 - 0.5 * f) }
    from_model { s = x + y  f = 2 * x / (x + y) }
  }
  two_branch_map {
    replaces = [u0, v0]
    coordinates { p : real  q : real }
    to_model   { u0 = p * p - 1  v0 = q }
    from_model { p = sqrt(u0 + 1)  q = v0 }
  }
}
transitions {
  inf : S --> E @ ((x + y) * 1 'per_day) * S * I / N0
  pro : E --> I @ (exp(u0) * 1 'per_day) * E
  rec : I --> R @ (exp(v0) * 1 'per_day) * I
}
init { S = N0 - 1  E = 0  I = 1  R = 0 }
simulate { from = 0 'days  to = 10 'days }
"#;
    let model = compile_camdl(src);
    let (est, _) = estimated_from_model(&model, &[("x", 2.0), ("y", 3.0), ("u0", 0.5), ("v0", 0.2)]);

    // Fixed target refused with actionable remedy.
    let (est_partial, _) = estimated_from_model(&model, &[("x", 2.0), ("u0", 0.5), ("v0", 0.2)]);
    let err = ParameterPlan::build(&est_partial, &model, &["good_map".into()], PlanCapabilities::PMMH_OR_MH)
        .expect_err("fixed target must be refused");
    assert!(err.contains("y") && err.contains("fixed"), "got: {err}");

    // Overlapping maps refused.
    let err = ParameterPlan::build(
        &est,
        &model,
        &["good_map".into(), "overlap_map".into()],
        PlanCapabilities::PMMH_OR_MH,
    )
    .expect_err("overlapping maps must be refused");
    assert!(err.contains("overlap"), "got: {err}");

    // Unknown map refused.
    let err = ParameterPlan::build(&est, &model, &["does_not_exist".into()], PlanCapabilities::PMMH_OR_MH)
        .expect_err("unknown map must be refused");
    assert!(err.contains("unknown reparameterization"), "got: {err}");

    // Bad maps each fail runtime validation!
    for bad in [
        "wrong_inverse",
        "singular_map",
        "half_support_inverse",
        "under_covering_map",
        "two_branch_map",
    ] {
        ParameterPlan::build(&est, &model, &[bad.into()], PlanCapabilities::PMMH_OR_MH)
            .expect_err(&format!("{bad} must fail runtime validation"));
    }

    // Transposed Jacobian mutation check.
    let rp_good = model.reparameterizations.iter().find(|r| r.name == "good_map").unwrap();
    let mut c_transposed = CompiledJointMap::compile(
        rp_good,
        &HashMap::new(),
        vec![ir::parameter::ParamKind::Positive; 2],
        vec![(0.0, f64::INFINITY); 2],
    )
    .unwrap();
    c_transposed.jacobian.swap(1, 2); // transpose 2x2 Jacobian
    c_transposed
        .validate_runtime(&[])
        .expect_err("transposed Jacobian must fail runtime validation");

    // Kind-domain violation on an unboxed target returns Err (fatal map fault),
    // never DecodeOutcome::OutOfBox.
    let mut bad_kind_model = model.clone();
    let rp_bad_idx = bad_kind_model
        .reparameterizations
        .iter()
        .position(|r| r.name == "good_map")
        .unwrap();
    // Replace x = s * f with x = s - 10 (positive for s > 10, negative for s < 10).
    bad_kind_model.reparameterizations[rp_bad_idx].to_model[0] = ir::reparam::MapExpr::BinOp(
        ir::reparam::MapBinOp {
            op: ir::expr::BinOp::Sub,
            left: Box::new(ir::reparam::MapExpr::Var(0)),
            right: Box::new(ir::reparam::MapExpr::Const(10.0)),
        },
    );
    let mut c_neg = CompiledJointMap::compile(
        &bad_kind_model.reparameterizations[rp_bad_idx],
        &HashMap::new(),
        vec![ir::parameter::ParamKind::Positive; 2],
        vec![(0.0, f64::INFINITY); 2],
    )
    .unwrap();
    c_neg.to_model[0] = CompiledMapExpr::BinOp {
        op: ir::expr::BinOp::Sub,
        left: Box::new(CompiledMapExpr::Var(0)),
        right: Box::new(CompiledMapExpr::Const(10.0)),
    };
    let mut theta_out = [0.0; 2];
    c_neg.eval_to_model(&[1.0, 0.5], &mut theta_out);
    assert!(theta_out[0] < 0.0);
    let err = c_neg.validate_runtime(&[]).expect_err("negative positive target must fail");
    assert!(err.message.contains("outside its kind domain"), "got: {}", err.message);

    // Extreme probability coordinate (z = ±20, share ≈ 1 - 2e-9 or 2e-9):
    // condition-4 precision term prevents spurious float64 halts on a valid map,
    // while still catching a wrong-branch error of order 1.
    let rp_good = model
        .reparameterizations
        .iter()
        .find(|r| r.name == "good_map")
        .unwrap();
    let c_good = CompiledJointMap::compile(
        rp_good,
        &HashMap::new(),
        vec![ir::parameter::ParamKind::Positive; 2],
        vec![(0.0, f64::INFINITY); 2],
    )
    .unwrap();
    let stats = c_good.validate_runtime(&[]).expect("good_map validates");
    assert!(stats.points_checked >= 26, "expected >= 26 checked points, got {}", stats.points_checked);
    assert!(stats.max_round_trip_err < 1e-12, "max_round_trip_err = {}", stats.max_round_trip_err);

    // Wrong-length extra start point is refused instead of silently skipped.
    let bad_start_err = c_good
        .validate_runtime(&[vec![1.0]])
        .expect_err("wrong-length start point must error");
    assert!(
        bad_start_err.message.contains("expected 2 target values"),
        "unexpected error: {}",
        bad_start_err.message
    );

    for &z_share in &[-20.0_f64, 20.0_f64] {
        let z_ext = [1.0, z_share];
        let mut q_ext = [0.0; 2];
        let mut theta_ext = [0.0; 2];
        c_good.constrain(&z_ext, &mut q_ext);
        c_good.eval_to_model(&q_ext, &mut theta_ext);
        c_good
            .check_round_trip_z(&z_ext, &theta_ext)
            .unwrap_or_else(|e| panic!("valid map should not halt at z_share={z_share}: {e}"));
        // Wrong branch at the same extreme coordinate still fails.
        let wrong_z = [1.0, z_share + 1.0];
        assert!(
            c_good.check_round_trip_z(&wrong_z, &theta_ext).is_err(),
            "order-1 branch error at z_share={z_share} must fail round-trip check"
        );
    }

    let plan_good = ParameterPlan::build(&est, &model, &["good_map".into()], PlanCapabilities::PMMH_OR_MH).unwrap();
    assert_eq!(plan_good.validation_stats().len(), 1);
    assert_eq!(plan_good.validation_stats()[0].map_name, "good_map");
    assert!(plan_good.validation_stats()[0].points_checked >= 26);
    let mut m_buf = vec![1.0; model.parameters.len()];
    assert!(matches!(
        plan_good.decode_checked(&[0.0, 0.0, 0.0, 0.0], &mut m_buf),
        Ok(DecodeOutcome::Valid(_))
    ));
}
