use crate::{
    compiled_model::CompiledModel,
    error::SimError,
    propensity::EvalCtx,
    resolved_expr::eval_resolved,
    state::{IntState, RealState},
};

/// Largest RK4 step taken on the real compartments; a longer interval is
/// split into equal sub-steps. Gillespie's inter-event gaps are unbounded,
/// and a single RK4 step over a long gap can accumulate significant error
/// for stiff real-compartment ODEs.
const RK4_DT_MAX: f64 = 0.5;

/// Advances every real compartment of a hybrid model by `dt` with classic
/// RK4, holding the integer state fixed throughout (piecewise-deterministic
/// Markov process semantics). An interval longer than `RK4_DT_MAX` is taken
/// as equal sub-steps against the same integer state.
pub fn rk4_step(
    model: &CompiledModel,
    int_s: &IntState,
    real_s: &mut RealState,
    params: &[f64],
    t: f64,
    dt: f64,
) -> Result<(), SimError> {
    let n = real_s.values.len();
    if n == 0 { return Ok(()); }

    if dt > RK4_DT_MAX {
        let n_substeps = (dt / RK4_DT_MAX).ceil() as usize;
        let sub_dt = dt / (n_substeps as f64);
        for i in 0..n_substeps {
            rk4_step_raw(model, int_s, real_s, params, t + (i as f64) * sub_dt, sub_dt)?;
        }
        return Ok(());
    }
    rk4_step_raw(model, int_s, real_s, params, t, dt)
}

fn rk4_step_raw(
    model: &CompiledModel,
    int_s: &IntState,
    real_s: &mut RealState,
    params: &[f64],
    t: f64,
    dt: f64,
) -> Result<(), SimError> {
    let n = real_s.values.len();
    if n == 0 { return Ok(()); }

    // k1
    let k1 = eval_ode_derivs(model, int_s, real_s, params, t, dt)?;

    // k2
    let mut s2 = RealState::from_vec(
        real_s.values.iter().zip(&k1).map(|(x, k)| x + 0.5 * dt * k).collect()
    );
    s2.clamp_nonneg();
    let k2 = eval_ode_derivs(model, int_s, &s2, params, t + 0.5 * dt, dt)?;

    // k3
    let mut s3 = RealState::from_vec(
        real_s.values.iter().zip(&k2).map(|(x, k)| x + 0.5 * dt * k).collect()
    );
    s3.clamp_nonneg();
    let k3 = eval_ode_derivs(model, int_s, &s3, params, t + 0.5 * dt, dt)?;

    // k4
    let mut s4 = RealState::from_vec(
        real_s.values.iter().zip(&k3).map(|(x, k)| x + dt * k).collect()
    );
    s4.clamp_nonneg();
    let k4 = eval_ode_derivs(model, int_s, &s4, params, t + dt, dt)?;

    // Combine
    for i in 0..n {
        real_s.values[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    Ok(())
}

fn eval_ode_derivs(
    model: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
    params: &[f64],
    t: f64,
    dt: f64,
) -> Result<Vec<f64>, SimError> {
    let ctx = EvalCtx { model, int_s, real_s, params, t, dt, projected: None, aux: None, int_float_override: None, per_eval: None, obs_flows: None, in_observation: false };
    // Indexed by real-compartment position, which is what `rk4_step_raw`
    // applies them by. Equations are in `ode {}` block order, which need not be
    // compartment declaration order, so each goes through `ode_real_indices`
    // (equation → real local index), as in `ode::ode_derivs`. A real
    // compartment with no equation keeps derivative 0.
    let mut derivs = vec![0.0; real_s.values.len()];
    for (eq_idx, &local) in model.ode_real_indices.iter().enumerate() {
        derivs[local] = eval_resolved(&model.resolved.ode_derivatives[eq_idx], &ctx);
    }
    Ok(derivs)
}
