//! Proposal `docs/dev/proposals/2026-12-21-no-invented-starts.md`:
//! building a runtime model with unbound estimated parameters must yield
//! the same structural capabilities, gradient pre-flight results, and
//! parameter-dependency sets as building with concrete parameter values,
//! and `bound_params()` must refuse any model with an unbound slot.

use std::collections::HashSet;
use std::path::Path;

use sim::compiled_model::CompiledModel;
use sim::inference::gradient_capability::preflight_gradient_ode;

fn load_golden(rel: &str) -> ir::Model {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(rel);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    ir::envelope_from_str(&text)
        .unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
        .model
}

fn with_all_values(model: &ir::Model, fill: f64) -> ir::Model {
    let mut m = model.clone();
    for p in &mut m.parameters {
        let v = if let Some((lo, hi)) = p.value.bounds() {
            if lo.is_finite() && hi.is_finite() {
                lo + (hi - lo) * fill
            } else if lo.is_finite() {
                lo + fill * 10.0
            } else {
                fill
            }
        } else {
            fill
        };
        p.value = p.value.with_value(v);
    }
    m
}

/// Proposal test 2 & part of test 6:
/// For models covering scheduled effects with constant fire times, sinusoidal,
/// periodic, spline and data forcings, a balance block, real compartments and
/// strata, `CompiledModel::with_unbound` agrees with
/// `CompiledModel::new` at two distinct valid value sets on capabilities,
/// gradient pre-flight, and parameter-dependency sets, and `bound_params`
/// refuses a model with any unbound slot. A Fourier forcing whose period reads
/// a parameter and a fire time that reads one have no golden; they are covered
/// from `.camdl` sources in `cli/tests/no_invented_starts.rs`.
#[test]
fn with_unbound_matches_new_on_capabilities_gradient_and_dependencies() {
    let fixtures = [
        "ocaml/golden/sir_basic.ir.json",
        "ocaml/golden/seir_seasonal_importation.ir.json",
        "ocaml/golden/sir_reservoir_mixed.ir.json",
        "ocaml/golden/seir_observations.ir.json",
        "ocaml/golden/seir_vaccine_seasonal.ir.json",
        "ocaml/golden/seir_pop_balance.ir.json",
        "ocaml/golden/seir_seasonal_patch.ir.json",
        "ocaml/golden/periodic_spline_param_coefs.ir.json",
        "ocaml/golden/bspline_param_coefs.ir.json",
        "ocaml/golden/flu_data_forcing.ir.json",
        "ocaml/golden/polio_spatial_5.ir.json",
    ];
    for rel in fixtures {
        let base = load_golden(rel);
        let m_a = with_all_values(&base, 0.25);
        let m_b = with_all_values(&base, 0.75);

        let c_a = CompiledModel::new(m_a.clone())
            .unwrap_or_else(|e| panic!("{rel} (set A): compile failed: {e:?}"));
        let c_b = CompiledModel::new(m_b.clone())
            .unwrap_or_else(|e| panic!("{rel} (set B): compile failed: {e:?}"));

        // Pick half of the parameters as unbound (leaving the other half bound
        // at set A's values, matching a fit's split between fixed and estimated).
        let unbound_indices: Vec<usize> = (0..m_a.parameters.len())
            .filter(|i| i % 2 == 0)
            .collect();
        let mut m_u = m_a.clone();
        for &idx in &unbound_indices {
            m_u.parameters[idx].value = match m_u.parameters[idx].value.clone() {
                ir::parameter::ParamValue::Estimated { bounds, prior, .. } => {
                    ir::parameter::ParamValue::Estimated { init: None, bounds, prior }
                }
                _ => ir::parameter::ParamValue::Required,
            };
        }
        let c_u = CompiledModel::with_unbound(m_u, &unbound_indices)
            .unwrap_or_else(|e| panic!("{rel} (unbound): compile failed: {e:?}"));

        // `bound_params()` succeeds on concrete models and fails on unbound models.
        assert!(c_a.bound_params().is_ok(), "{rel}: concrete model A must have bound_params");
        assert!(c_b.bound_params().is_ok(), "{rel}: concrete model B must have bound_params");
        if !unbound_indices.is_empty() {
            assert!(
                c_u.bound_params().is_err(),
                "{rel}: unbound model must refuse bound_params()"
            );
        }

        // Capabilities agree across all three builds.
        assert_eq!(
            c_u.required_capabilities(),
            c_a.required_capabilities(),
            "{rel}: capabilities differ between with_unbound and new(A)"
        );
        assert_eq!(
            c_a.required_capabilities(),
            c_b.required_capabilities(),
            "{rel}: capabilities differ between new(A) and new(B)"
        );

        // Parameter-dependency and structural sets agree across all three builds.
        assert_eq!(c_u.param_index, c_a.param_index, "{rel}: param_index differs");
        assert_eq!(c_a.param_index, c_b.param_index, "{rel}: param_index differs");
        assert_eq!(c_u.time_dep_transitions, c_a.time_dep_transitions, "{rel}: time_dep_transitions differs");
        assert_eq!(c_a.time_dep_transitions, c_b.time_dep_transitions, "{rel}: time_dep_transitions differs");
        assert_eq!(c_u.source_groups, c_a.source_groups, "{rel}: source_groups differs");
        assert_eq!(c_u.fire_times, c_a.fire_times, "{rel}: fire_times differs");
        assert_eq!(c_u.init_order, c_a.init_order, "{rel}: init_order differs");
        assert_eq!(c_u.has_init_law, c_a.has_init_law, "{rel}: has_init_law differs");
        assert_eq!(c_u.init_depends_on_law, c_a.init_depends_on_law, "{rel}: init_depends_on_law differs");
        assert_eq!(c_u.time_func_cache.len(), c_a.time_func_cache.len(), "{rel}: time_func_cache len differs");

        // The gradient pre-flight gives the same answer, and for a refusal
        // the same message, when estimating the unbound parameters.
        let est_names: HashSet<&str> = unbound_indices
            .iter()
            .map(|&i| m_a.parameters[i].name.as_str())
            .collect();
        let fixed_only_params: Vec<f64> = c_a
            .bound_params()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, &v)| if unbound_indices.contains(&i) { f64::NAN } else { v })
            .collect();
        let g_u = preflight_gradient_ode(&c_u, &fixed_only_params, &est_names);
        let g_a = preflight_gradient_ode(&c_a, c_a.bound_params().unwrap(), &est_names);
        let g_b = preflight_gradient_ode(&c_b, c_b.bound_params().unwrap(), &est_names);
        let said = |g: &Result<(), sim::error::SimError>| g.as_ref().map_err(|e| e.to_string()).err();
        assert_eq!(said(&g_u), said(&g_a), "{rel}: preflight_gradient_ode differs between with_unbound and new(A)");
        assert_eq!(said(&g_a), said(&g_b), "{rel}: preflight_gradient_ode differs between new(A) and new(B)");
    }
}
