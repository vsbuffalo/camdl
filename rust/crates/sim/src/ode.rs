use std::ops::ControlFlow;

use crate::{
    boundary_times::OutputTimes,
    compiled_model::{CompiledModel, FastStoich},
    config::{OdeConfig, SimConfig},
    error::SimError,
    flat_eval::{self, FlatCache, RateKernel},
    propensity::{eval_propensities, guard_propensity, EvalCtx},
    resolved_expr::{eval_deriv_entry, eval_emitted_grad, eval_resolved},
    schedule::{Cursor, Schedule, MIN_STEP_EPS},
    simulate::Simulate,
    state::{Flows, IntState, RealState, Snapshot, Trajectory},
};

/// Relative threshold beyond which a compartment's negative post-step value
/// counts as a *meaningful* negative excursion (a real RK4 overshoot), versus float roundoff
/// on a near-zero compartment. A meaningful excursion is refused as
/// [`SimError::OdeStepNegative`] on every path; a roundoff undershoot
/// (scale·~1e-15, far below this) is set to 0. Compared against
/// `max(|compartment before the step|, 1)`, so it also floors at `1e-9`
/// absolute for sub-unit compartments. See the check in `rk4_step`.
const NEG_STATE_CLAMP_EPS: f64 = 1e-9;

/// Tolerance for treating two times as coincident on the ODE gradient recorder's
/// obs grid: an integration boundary within this of an observation time counts as
/// *at* that obs (record + reset), and the coarse-burn-in output filter keeps an
/// output sitting within this of its coincident obs.
const OBS_COINCIDENCE_EPS: f64 = 1e-9;

pub struct OdeSim;

impl Simulate for OdeSim {
    fn run(
        &self,
        model: &CompiledModel,
        params: &[f64],
        _seed: u64,
        config: &SimConfig,
    ) -> Result<Trajectory, SimError> {
        let cfg = match config {
            SimConfig::Ode(c) => c,
            _ => return Err(SimError::ConfigMismatch {
                expected: "Ode",
                got: config.variant_name(),
            }),
        };
        // The generic `Simulate` (forward-sim) path never coarsens: coarse burn-in
        // is a fit-time likelihood option threaded through `run_ode` directly (see
        // `compute_ode_loglik`), never the plain simulate surface.
        run_ode(model, params, cfg, None, None)
    }

    fn capabilities(&self) -> crate::Capabilities {
        // RUNTIME_DT: the RK4 flow accumulation evaluates a `dt`-referencing
        // rate at the realized substep length (`dt_actual`); see
        // `tests/ode_dt_rate_flow.rs`.
        // TIME_VARYING_RATES: the integrator evaluates every rate at each
        // stage time.
        crate::Capabilities::REAL_COMPARTMENTS
            | crate::Capabilities::RUNTIME_DT
            | crate::Capabilities::TIME_VARYING_RATES
    }

    fn name(&self) -> &'static str { "ode" }
}

/// Refuse a starting state with an integer compartment below zero, as the
/// chain-binomial and Gillespie backends do: the same `NegativeCount` error,
/// naming the compartment and its value, with the cause read off `init {}`
/// ([`CompiledModel::negative_initial_state_cause`]). Called on the state the
/// first step integrates from, after the effects at `t_start` have applied.
///
/// Without it a negative start is integrated: `rk4_step` charges a step only
/// for the negative part it creates, so the first step runs a negative flow
/// out of the compartment and clamps it to zero, and every compartment whose
/// `init {}` entry subtracted it (`R = N0 - S - I`) keeps the excess, so the
/// population total is wrong for the whole run.
///
/// An integer compartment is negative here when it rounds below zero, the
/// test the stochastic backends apply to the rounded start; the balance target
/// is exempt, as there.
fn refuse_negative_start(model: &CompiledModel, int_vals: &[f64], t: f64) -> Result<(), SimError> {
    let bal_idx = model.balance.as_ref().map(|b| b.local_int_idx);
    match int_vals.iter().enumerate().find(|&(i, &x)| x.round() < 0.0 && Some(i) != bal_idx) {
        Some((i, &x)) => Err(SimError::NegativeCount {
            compartment: model.int_compartment_name(i),
            attempted_value: x.round() as i64,
            t,
            cause: model.negative_initial_state_cause(i),
        }),
        None => Ok(()),
    }
}

/// Sentinel `flow_slot` meaning a transition's flow is not tracked by the
/// current run (e.g. unobserved transition during `compute_ode_loglik`).
const NO_FLOW: u32 = u32::MAX;

/// Run-length compressed ODE derivative op in exact transition-declaration
/// order (`tr_idx = 0..n_tr`). Consecutive linear transitions sharing a factor
/// and stride-1 compartment ranges coalesce into tight auto-vectorizable slice
/// loops, preserving bit-for-bit `d_int` accumulation order.
#[derive(Clone, Copy, Debug)]
enum OdeOp {
    /// `src0+k --> dst0+k` at `factor * int[src0+k]`, disjoint `[src0..+len]` & `[dst0..+len]`.
    MoveRun { factor_slot: u32, src0: u32, dst0: u32, len: u32, flow0: u32 },
    /// `src0+k -->` at `factor * int[src0+k]`.
    DrainRun { factor_slot: u32, src0: u32, len: u32, flow0: u32 },
    /// `--> dst0+k` at `factor * int[dst0+k]` (self-proportional inflow, e.g. immigration).
    BirthSelfRun { factor_slot: u32, dst0: u32, len: u32, flow0: u32 },
    /// Single `LinearInt` transition with non-contiguous or general stoichiometry.
    LinearSingle { factor_slot: u32, comp: u32, tr_idx: u32, flow_slot: u32 },
    /// General scalar or bytecode-tape transition.
    GeneralSingle { tr_idx: u32, flow_slot: u32 },
}

/// Precomputed ODE derivative plan for a model + optional tracked flow subset.
struct OdePlan {
    ops: Vec<OdeOp>,
    /// Per-transition slot in `d_flow`, or `NO_FLOW` when untracked (used on
    /// the cold guarded fallback path).
    flow_slot: Vec<u32>,
    n_tracked_flows: usize,
}

impl OdePlan {
    fn build(model: &CompiledModel, flow_subset: Option<&[usize]>) -> Self {
        let n_tr = model.model.transitions.len();
        let (flow_slot, n_tracked_flows) = match flow_subset {
            None => ((0..n_tr as u32).collect::<Vec<_>>(), n_tr),
            Some(subset) => {
                let mut slots = vec![NO_FLOW; n_tr];
                for (k, &tr_idx) in subset.iter().enumerate() {
                    if tr_idx < n_tr {
                        slots[tr_idx] = k as u32;
                    }
                }
                (slots, subset.len())
            }
        };

        let fast_rates = &model.resolved.flat_vm.fast_rates;
        let fast_stoich = &model.fast_stoich;
        let mut ops = Vec::with_capacity(n_tr.min(128));
        let mut i = 0usize;
        while i < n_tr {
            match (fast_rates[i], fast_stoich[i]) {
                (RateKernel::LinearInt { factor_slot, comp, .. }, FastStoich::Move { src, dst })
                    if comp == src && src != dst =>
                {
                    let flow0 = flow_slot[i];
                    let mut len = 1u32;
                    while i + (len as usize) < n_tr {
                        let j = i + (len as usize);
                        let flow_ok = if flow0 == NO_FLOW {
                            flow_slot[j] == NO_FLOW
                        } else {
                            flow_slot[j] == flow0 + len
                        };
                        if !flow_ok { break; }
                        match (fast_rates[j], fast_stoich[j]) {
                            (
                                RateKernel::LinearInt { factor_slot: fs2, comp: c2, .. },
                                FastStoich::Move { src: s2, dst: d2 },
                            ) if fs2 == factor_slot
                                && c2 == s2
                                && s2 == src + len
                                && d2 == dst + len
                                && (src + len < dst || dst + len < src) =>
                            {
                                len += 1;
                            }
                            _ => break,
                        }
                    }
                    ops.push(OdeOp::MoveRun { factor_slot, src0: src, dst0: dst, len, flow0 });
                    i += len as usize;
                }
                (RateKernel::LinearInt { factor_slot, comp, .. }, FastStoich::Drain(src))
                    if comp == src =>
                {
                    let flow0 = flow_slot[i];
                    let mut len = 1u32;
                    while i + (len as usize) < n_tr {
                        let j = i + (len as usize);
                        let flow_ok = if flow0 == NO_FLOW {
                            flow_slot[j] == NO_FLOW
                        } else {
                            flow_slot[j] == flow0 + len
                        };
                        if !flow_ok { break; }
                        match (fast_rates[j], fast_stoich[j]) {
                            (
                                RateKernel::LinearInt { factor_slot: fs2, comp: c2, .. },
                                FastStoich::Drain(s2),
                            ) if fs2 == factor_slot && c2 == s2 && s2 == src + len => {
                                len += 1;
                            }
                            _ => break,
                        }
                    }
                    ops.push(OdeOp::DrainRun { factor_slot, src0: src, len, flow0 });
                    i += len as usize;
                }
                (RateKernel::LinearInt { factor_slot, comp, .. }, FastStoich::Birth(dst))
                    if comp == dst =>
                {
                    let flow0 = flow_slot[i];
                    let mut len = 1u32;
                    while i + (len as usize) < n_tr {
                        let j = i + (len as usize);
                        let flow_ok = if flow0 == NO_FLOW {
                            flow_slot[j] == NO_FLOW
                        } else {
                            flow_slot[j] == flow0 + len
                        };
                        if !flow_ok { break; }
                        match (fast_rates[j], fast_stoich[j]) {
                            (
                                RateKernel::LinearInt { factor_slot: fs2, comp: c2, .. },
                                FastStoich::Birth(d2),
                            ) if fs2 == factor_slot && c2 == d2 && d2 == dst + len => {
                                len += 1;
                            }
                            _ => break,
                        }
                    }
                    ops.push(OdeOp::BirthSelfRun { factor_slot, dst0: dst, len, flow0 });
                    i += len as usize;
                }
                (RateKernel::LinearInt { factor_slot, comp, .. }, _) => {
                    ops.push(OdeOp::LinearSingle {
                        factor_slot,
                        comp,
                        tr_idx: i as u32,
                        flow_slot: flow_slot[i],
                    });
                    i += 1;
                }
                _ => {
                    ops.push(OdeOp::GeneralSingle { tr_idx: i as u32, flow_slot: flow_slot[i] });
                    i += 1;
                }
            }
        }
        OdePlan { ops, flow_slot, n_tracked_flows }
    }
}

/// Reusable evaluation workspace owned by one ODE run (zero heap allocations
/// and zero thread-local accesses inside the per-stage derivative loop).
/// On drop, merges its flat-cache hit tally back into the thread-local counter
/// so `resolved_expr::take_binding_cache_hits` observes ODE cache reuse.
struct OdeEvalWorkspace {
    dummy_int_s: IntState,
    real_s: RealState,
    flat_cache: FlatCache,
    flat_scratch: Vec<f64>,
    factor_vals: Vec<f64>,
    plan: OdePlan,
    cache_on: bool,
}

impl OdeEvalWorkspace {
    fn new(model: &CompiledModel, ni: usize, nr: usize, flow_subset: Option<&[usize]>) -> Self {
        let vm = &model.resolved.flat_vm;
        let mut flat_cache = FlatCache::new(vm.n_bindings);
        flat_cache.ensure_sized(vm.n_bindings, vm.cse_progs.len(), model.time_func_cache.len());
        let cap = flat_eval::scratch_capacity(vm);
        let cache_on = !crate::resolved_expr::binding_cache_disabled(model);
        let plan = OdePlan::build(model, flow_subset);
        OdeEvalWorkspace {
            dummy_int_s: IntState::from_vec(vec![0_i64; ni]),
            real_s: RealState::from_vec(vec![0.0; nr]),
            flat_cache,
            flat_scratch: Vec::with_capacity(cap),
            factor_vals: vec![0.0; vm.linear_factors.len()],
            plan,
            cache_on,
        }
    }
}

impl Drop for OdeEvalWorkspace {
    fn drop(&mut self) {
        crate::propensity::add_flat_binding_cache_hits(self.flat_cache.take_hits());
    }
}

/// Preallocated stage buffers for fixed-step RK4, allocated once per ODE run
/// so `rk4_step` performs zero heap allocations per step.
struct Rk4Workspace {
    k1i: Vec<f64>,
    k2i: Vec<f64>,
    k3i: Vec<f64>,
    k4i: Vec<f64>,
    k1r: Vec<f64>,
    k2r: Vec<f64>,
    k3r: Vec<f64>,
    k4r: Vec<f64>,
    k1f: Vec<f64>,
    k2f: Vec<f64>,
    k3f: Vec<f64>,
    k4f: Vec<f64>,
    s2i: Vec<f64>,
    s2r: Vec<f64>,
    s3i: Vec<f64>,
    s3r: Vec<f64>,
    s4i: Vec<f64>,
    s4r: Vec<f64>,
    new_int: Vec<f64>,
    new_real: Vec<f64>,
    eval: OdeEvalWorkspace,
}

impl Rk4Workspace {
    fn new(model: &CompiledModel, ni: usize, nr: usize, flow_subset: Option<&[usize]>) -> Self {
        let eval = OdeEvalWorkspace::new(model, ni, nr, flow_subset);
        let nf = eval.plan.n_tracked_flows;
        Rk4Workspace {
            k1i: vec![0.0; ni],
            k2i: vec![0.0; ni],
            k3i: vec![0.0; ni],
            k4i: vec![0.0; ni],
            k1r: vec![0.0; nr],
            k2r: vec![0.0; nr],
            k3r: vec![0.0; nr],
            k4r: vec![0.0; nr],
            k1f: vec![0.0; nf],
            k2f: vec![0.0; nf],
            k3f: vec![0.0; nf],
            k4f: vec![0.0; nf],
            s2i: vec![0.0; ni],
            s2r: vec![0.0; nr],
            s3i: vec![0.0; ni],
            s3r: vec![0.0; nr],
            s4i: vec![0.0; ni],
            s4r: vec![0.0; nr],
            new_int: vec![0.0; ni],
            new_real: vec![0.0; nr],
            eval,
        }
    }
}

#[inline(always)]
fn apply_fast_stoich(model: &CompiledModel, tr_idx: usize, rate: f64, d_int: &mut [f64]) {
    match model.fast_stoich[tr_idx] {
        FastStoich::Move { src, dst } => {
            d_int[src as usize] -= rate;
            d_int[dst as usize] += rate;
        }
        FastStoich::Drain(src) => {
            d_int[src as usize] -= rate;
        }
        FastStoich::Birth(dst) => {
            d_int[dst as usize] += rate;
        }
        FastStoich::General { start, len } => {
            let s = start as usize;
            let entries = &model.flat_stoich_entries[s..s + len as usize];
            for &(local, delta) in entries {
                d_int[local as usize] += delta * rate;
            }
        }
    }
}

/// Evaluate ODE derivatives at the current (int_vals, real_vals) state.
///
/// Integer compartments are read at their full f64 value through
/// `EvalCtx::int_float_override`. Rounding them to i64 at every stage would
/// quantize the state, with O(1/N) relative error that causes premature
/// extinction at small N; rounding happens only when snapshotting to the
/// output trajectory.
///
/// `d_flow[i]` receives the augmented-flow derivative `dc_i/dt = propensity_i`
/// (one per transition), the same per-transition propensities computed for the
/// compartment derivatives, so carrying flows through the RK4 stages costs no
/// extra rate evaluation. The incidence is therefore integrated to the same
/// order as the state, from the unrounded state the integrator sees.
/// Scan `(int_vals, real_vals)` once per stage to obtain:
/// - `in_support`: true iff no compartment is negative (`stage_in_support`)
/// - `all_int_nonneg_finite`: true iff every int compartment is finite and `>= 0`
/// - `max_int`: maximum int compartment value (when `all_int_nonneg_finite`)
#[inline]
fn scan_stage_support(int_vals: &[f64], real_vals: &[f64]) -> (bool, bool, f64) {
    let mut in_support = true;
    let mut all_int_safe = true;
    let mut max_int = 0.0_f64;
    for &x in int_vals {
        if x < 0.0 {
            in_support = false;
            all_int_safe = false;
        } else if x.is_finite() {
            if x > max_int { max_int = x; }
        } else {
            all_int_safe = false;
        }
    }
    if in_support {
        for &x in real_vals {
            if x < 0.0 {
                in_support = false;
                break;
            }
        }
    }
    (in_support, all_int_safe, max_int)
}

#[allow(clippy::too_many_arguments)]
fn ode_derivs(
    model: &CompiledModel,
    int_vals: &[f64],
    real_vals: &[f64],
    params: &[f64],
    t: f64,
    dt: f64,
    per_eval: Option<&[f64]>,
    d_int: &mut [f64],
    d_real: &mut [f64],
    d_flow: &mut [f64],
    ws: &mut OdeEvalWorkspace,
) -> Result<(), SimError> {
    if !real_vals.is_empty() {
        ws.real_s.values.copy_from_slice(real_vals);
    }

    let ctx = EvalCtx {
        model,
        int_s: &ws.dummy_int_s,
        real_s: &ws.real_s,
        params,
        t,
        dt,
        projected: None,
        aux: None,
        int_float_override: Some(int_vals),
        per_eval,
    obs_flows: None, in_observation: false };

    let (guarded, all_int_safe, max_int) = scan_stage_support(int_vals, real_vals);
    let n_tr = model.model.transitions.len();
    let vm = &model.resolved.flat_vm;
    d_int.fill(0.0);

    if ws.cache_on {
        ws.flat_cache.activate();
        flat_eval::prepare_cse(vm, &ctx, &mut ws.flat_scratch, &mut ws.flat_cache);
        let (all_factors_safe, max_factor) = flat_eval::eval_linear_factors(
            vm, &ctx, &mut ws.flat_scratch, &mut ws.flat_cache, &mut ws.factor_vals,
        );
        // When every linear factor and every int compartment is finite and >= 0,
        // and `max_factor * max_int` is finite, every `factor * x` is provably
        // finite and >= 0 — no per-transition guard needed on linear ops.
        let linear_safe = !guarded || (all_int_safe && all_factors_safe && (max_factor * max_int).is_finite());
        if linear_safe {
            let factors = &ws.factor_vals;
            for &op in &ws.plan.ops {
                match op {
                    OdeOp::MoveRun { factor_slot, src0, dst0, len, flow0 } => {
                        let f = factors[factor_slot as usize];
                        let s0 = src0 as usize;
                        let d0 = dst0 as usize;
                        let n = len as usize;
                        let x = &int_vals[s0..s0 + n];
                        let (d_src, d_dst) = if s0 < d0 {
                            let (lo, hi) = d_int.split_at_mut(d0);
                            (&mut lo[s0..s0 + n], &mut hi[..n])
                        } else {
                            let (lo, hi) = d_int.split_at_mut(s0);
                            (&mut hi[..n], &mut lo[d0..d0 + n])
                        };
                        if flow0 == NO_FLOW {
                            for k in 0..n {
                                let r = f * x[k];
                                d_src[k] -= r;
                                d_dst[k] += r;
                            }
                        } else {
                            let fl = &mut d_flow[flow0 as usize..flow0 as usize + n];
                            for k in 0..n {
                                let r = f * x[k];
                                fl[k] = r;
                                d_src[k] -= r;
                                d_dst[k] += r;
                            }
                        }
                    }
                    OdeOp::DrainRun { factor_slot, src0, len, flow0 } => {
                        let f = factors[factor_slot as usize];
                        let s0 = src0 as usize;
                        let n = len as usize;
                        let x = &int_vals[s0..s0 + n];
                        let d_src = &mut d_int[s0..s0 + n];
                        if flow0 == NO_FLOW {
                            for k in 0..n {
                                d_src[k] -= f * x[k];
                            }
                        } else {
                            let fl = &mut d_flow[flow0 as usize..flow0 as usize + n];
                            for k in 0..n {
                                let r = f * x[k];
                                fl[k] = r;
                                d_src[k] -= r;
                            }
                        }
                    }
                    OdeOp::BirthSelfRun { factor_slot, dst0, len, flow0 } => {
                        let f = factors[factor_slot as usize];
                        let d0 = dst0 as usize;
                        let n = len as usize;
                        let x = &int_vals[d0..d0 + n];
                        let d_dst = &mut d_int[d0..d0 + n];
                        if flow0 == NO_FLOW {
                            for k in 0..n {
                                d_dst[k] += f * x[k];
                            }
                        } else {
                            let fl = &mut d_flow[flow0 as usize..flow0 as usize + n];
                            for k in 0..n {
                                let r = f * x[k];
                                fl[k] = r;
                                d_dst[k] += r;
                            }
                        }
                    }
                    OdeOp::LinearSingle { factor_slot, comp, tr_idx, flow_slot } => {
                        let rate = factors[factor_slot as usize] * int_vals[comp as usize];
                        if flow_slot != NO_FLOW {
                            d_flow[flow_slot as usize] = rate;
                        }
                        apply_fast_stoich(model, tr_idx as usize, rate, d_int);
                    }
                    OdeOp::GeneralSingle { tr_idx, flow_slot } => {
                        let i = tr_idx as usize;
                        let raw = flat_eval::eval_rate_prepared(
                            vm, i, &ctx, &mut ws.flat_scratch, &mut ws.flat_cache,
                        );
                        let rate = if guarded { guard_propensity(raw, i, &ctx)? } else { raw };
                        if flow_slot != NO_FLOW {
                            d_flow[flow_slot as usize] = rate;
                        }
                        apply_fast_stoich(model, i, rate, d_int);
                    }
                }
            }
        } else {
            // Cold fallback: a factor or compartment is negative/NaN/overflowing;
            // evaluate in exact transition order so guard_propensity reports the
            // first offending transition identically.
            for i in 0..n_tr {
                let raw = flat_eval::eval_rate_prepared(
                    vm, i, &ctx, &mut ws.flat_scratch, &mut ws.flat_cache,
                );
                let rate = guard_propensity(raw, i, &ctx)?;
                let fs = ws.plan.flow_slot[i];
                if fs != NO_FLOW {
                    d_flow[fs as usize] = rate;
                }
                apply_fast_stoich(model, i, rate, d_int);
            }
        }
    } else {
        ws.flat_cache.deactivate();
        for i in 0..n_tr {
            if vm.rates[i].has_table_lookup {
                crate::resolved_expr::clear_table_oob();
            }
            let raw = flat_eval::eval_flat(
                vm, &vm.rates[i], &ctx, &mut ws.flat_scratch, &mut ws.flat_cache,
            );
            let rate = if guarded { guard_propensity(raw, i, &ctx)? } else { raw };
            let fs = ws.plan.flow_slot[i];
            if fs != NO_FLOW {
                d_flow[fs as usize] = rate;
            }
            apply_fast_stoich(model, i, rate, d_int);
        }
    }

    // Real compartment derivatives from explicit ODE equations.
    if !model.model.ode_equations.is_empty() {
        d_real.fill(0.0);
        let _cache = crate::resolved_expr::CacheScope::enter(model);
        for (eq_idx, _eq) in model.model.ode_equations.iter().enumerate() {
            let local = model.ode_real_indices[eq_idx];
            d_real[local] = eval_resolved(&model.resolved.ode_derivatives[eq_idx], &ctx);
        }
    }

    Ok(())
}

/// The forward-sensitivity blocks carried alongside `(x, flow)` as augmented
/// state. `d` is the number of estimated parameters.
///
/// - `state[i*d + p] = ∂x_i/∂θ_p` — the compartment sensitivity `S`, chained
///   against `∂g/∂x` for `Prevalence` (`Instant`) observation streams.
/// - `flow[r*d + p]  = ∂(cumulative flow_r)/∂θ_p` — the **raw per-transition
///   incidence-flow derivative** `acc_sens`, carrying no stoichiometry (each
///   transition owns its own flow slot `r`), which the `Incidence` (`Interval`)
///   chain rule folds per stream. It is distinct from `state`'s
///   stoich-weighted `Ṡ`: reusing `Ṡ` for the accumulator would compute a
///   net-compartment-change sensitivity, not an incidence-flow one, and so a
///   wrong gradient with no error.
struct Sens {
    state: Vec<f64>, // n_int × d, row-major
    flow: Vec<f64>,  // n_transitions × d, row-major
}

/// Forward-sensitivity derivatives, assembled sparse and transitionwise
/// rather than as a dense `n×n` matrix product: at national scale `n` is in
/// the hundreds to thousands and the dense form would dominate the cost. For each transition `r`, its `total_dr_dθ[p]` chains the
/// param-gradient with the state-gradient through `S`, then feeds **both** blocks:
///
/// ```text
/// total_dr_dθ[p] = ∂rate_r/∂θ_p + Σ_j ∂rate_r/∂x_j · S[j,p]
/// d_state[:, p] += stoich_r · total_dr_dθ[p]     # Ṡ — state Jacobian through stoich
/// d_flow[r,  p]  = total_dr_dθ[p]                # ∂flow_r/∂θ — raw, no stoich
/// ```
///
/// `param_model_idx[p]` maps estimated param `p` to its model parameter index (the
/// param-keyed `rate_grad` lookup). `s` is `S` at the current stage state
/// (`n_int × d`); `d_state` (`n_int × d`) and `d_flow` (`n_tr × d`) receive the
/// derivatives. The eval context is the one [`ode_derivs`] builds (propensities
/// at the unrounded float state via `int_float_override`), so `J_x`/`J_θ` are
/// evaluated at exactly the state the integrator sees. Integer compartments
/// only (transition-driven): real ODE-equation compartments carry no
/// sensitivity, and the gradient gate refuses models that have them.
fn sensitivity_derivs(
    model: &CompiledModel,
    int_vals: &[f64],
    real_vals: &[f64],
    params: &[f64],
    param_model_idx: &[usize],
    t: f64,
    dt: f64,
    per_eval: Option<&[f64]>,
    s: &[f64],
    d_state: &mut [f64],
    d_flow: &mut [f64],
) {
    let d = param_model_idx.len();
    let int_s = IntState::from_vec(vec![0_i64; int_vals.len()]);
    let real_s = RealState::from_vec(real_vals.to_vec());
    let ctx = EvalCtx {
        model, int_s: &int_s, real_s: &real_s, params, t, dt,
        projected: None,
        aux: None,
        int_float_override: Some(int_vals),
        per_eval,
    obs_flows: None, in_observation: false };
    let _cache = crate::resolved_expr::CacheScope::enter(model);

    for v in d_state.iter_mut() { *v = 0.0; }
    // Scratch for a transition's state-Jacobian entries ∂rate_r/∂x_j. Each entry is
    // independent of the parameter column `p` (only the `S[j,p]` multiplier
    // varies), so it is evaluated during the first column (`p == 0`), stashed, and
    // reused for columns `p > 0` instead of re-walking each derivative expression
    // `d` times. Reused across transitions (one amortized allocation).
    //
    // `ctx` is fixed for the whole call, so `eval_deriv_entry` is a pure function
    // of its entry here: the value stashed in `jx[k]` during column 0 is exactly
    // what columns p>0 would get by re-evaluating it. (The binding cache is a pure
    // memo keyed on slot and generation, so it returns the same number whichever
    // expression reaches a slot first; `tests/gate_binding_cache_ab.rs` pins that.)
    //
    // The accumulation into `total` is order-sensitive: it starts at J_θ and adds
    // the J_x·S terms left to right. Evaluating all of J_x ahead of J_θ and summing
    // as (Σ_j J_x·S) + J_θ can change the result in its last bits, because
    // floating-point addition is not associative. Keep every column's sum in
    // J_θ-first order.
    let mut jx: Vec<f64> = Vec::new();
    for (tr_idx, stoich) in model.transition_stoich.iter().enumerate() {
        let rate_grad = &model.resolved.rate_grads_indexed[tr_idx];            // param-keyed ∂rate/∂θ
        let rate_state_grad = &model.resolved.rate_state_grads_indexed[tr_idx].0; // comp-keyed ∂rate/∂x
        jx.clear();
        for p in 0..d {
            // total_dr_dθ[p] = ∂rate/∂θ_p + Σ_j ∂rate/∂x_j · S[j, p]  (chain through state)
            let mut total = eval_emitted_grad(rate_grad, param_model_idx[p], &ctx);
            if p == 0 {
                for (j, entry) in rate_state_grad.iter() {
                    let v = eval_deriv_entry(entry, &ctx);
                    jx.push(v);
                    total += v * s[j * d + p];
                }
            } else {
                for (k, (j, _entry)) in rate_state_grad.iter().enumerate() {
                    total += jx[k] * s[j * d + p];
                }
            }
            // ∂flow_r/∂θ_p = total_dr_dθ[p] — the raw per-transition flow
            // derivative (dc_r/dt = rate_r, so d(∂c_r/∂θ)/dt = ∂rate_r/∂θ), no
            // stoichiometry: each transition owns flow slot `tr_idx`.
            d_flow[tr_idx * d + p] = total;
            // Ṡ[:, p] += stoich_r · total_dr_dθ[p]  — the state Jacobian through
            // stoichiometry (distinct from the raw incidence-flow derivative).
            for &(local, delta) in stoich {
                d_state[local * d + p] += delta as f64 * total;
            }
        }
    }
}

/// Single RK4 step over the combined (int_vals, real_vals) state, optionally
/// carrying the augmented flow.
///
/// When `flow` is `Some`, the per-transition cumulative flow integrals ride
/// along as augmented state: `dc_i/dt = propensity_i` integrated by the same RK4
/// stages as the compartments. Because `dc/dt` depends only on (int, real,
/// t), never on `c` itself, the flow needs no stage-state perturbation; its
/// stage slopes are exactly the `d_flow` each `ode_derivs` already returns.
/// Flow is not clamped (a monotone non-decreasing accumulator; propensities ≥ 0).
///
/// When `flow` is `None` the compartment integration is identical and flow is
/// left to the caller (the `Expr::Dt` / RUNTIME_DT Euler path).
#[allow(clippy::too_many_arguments)]
fn rk4_step(
    model: &CompiledModel,
    int_vals: &mut [f64],
    real_vals: &mut [f64],
    flow: Option<&mut Vec<f64>>,
    params: &[f64],
    t: f64,
    dt: f64,
    per_eval: Option<&[f64]>,
    // Optional forward-sensitivity blocks `S = ∂x/∂θ` and `acc_sens =
    // ∂flow/∂θ` ([`Sens`]), carried by the same four RK4 stages as the state so
    // `J_x`, `J_θ`, `S`, and `acc_sens` advance in lockstep (the augmented
    // `(x, flow, S, acc_sens)` system). `None` ⇒ the value-only path; the
    // sensitivity blocks never feed into the state arithmetic, so the value is
    // the same either way. `param_model_idx` maps each of the `d` sensitivity
    // columns to its model parameter index.
    sens: Option<&mut Sens>,
    param_model_idx: &[usize],
    ws: &mut Rk4Workspace,
) -> Result<(), SimError> {
    let ni = int_vals.len();
    let nr = real_vals.len();
    let nf = ws.k1f.len();
    let d = param_model_idx.len();
    let half_dt = 0.5 * dt;

    // k1
    ode_derivs(
        model, int_vals, real_vals, params, t, dt, per_eval,
        &mut ws.k1i, &mut ws.k1r, &mut ws.k1f, &mut ws.eval,
    )?;

    // k2
    for i in 0..ni { ws.s2i[i] = int_vals[i] + half_dt * ws.k1i[i]; }
    for i in 0..nr { ws.s2r[i] = real_vals[i] + half_dt * ws.k1r[i]; }
    ode_derivs(
        model, &ws.s2i, &ws.s2r, params, t + half_dt, dt, per_eval,
        &mut ws.k2i, &mut ws.k2r, &mut ws.k2f, &mut ws.eval,
    )?;

    // k3
    for i in 0..ni { ws.s3i[i] = int_vals[i] + half_dt * ws.k2i[i]; }
    for i in 0..nr { ws.s3r[i] = real_vals[i] + half_dt * ws.k2r[i]; }
    ode_derivs(
        model, &ws.s3i, &ws.s3r, params, t + half_dt, dt, per_eval,
        &mut ws.k3i, &mut ws.k3r, &mut ws.k3f, &mut ws.eval,
    )?;

    // k4
    for i in 0..ni { ws.s4i[i] = int_vals[i] + dt * ws.k3i[i]; }
    for i in 0..nr { ws.s4r[i] = real_vals[i] + dt * ws.k3r[i]; }
    ode_derivs(
        model, &ws.s4i, &ws.s4r, params, t + dt, dt, per_eval,
        &mut ws.k4i, &mut ws.k4r, &mut ws.k4f, &mut ws.eval,
    )?;

    // Sensitivity stage slopes: the augmented `(x, flow, S, acc_sens)` system
    // evaluated at the same four stage states as x.
    let stage_state = ni * d;
    let stage_flow = model.model.transitions.len() * d;
    let (ks_state, ks_flow) = if let Some(ref s) = sens {
        let mut d_state = vec![0.0f64; stage_state];
        let mut d_flow = vec![0.0f64; stage_flow];
        let mut ks_state = [const { Vec::new() }; 4];
        let mut ks_flow = [const { Vec::new() }; 4];

        // k1 at the entry S.
        sensitivity_derivs(model, int_vals, real_vals, params, param_model_idx, t, dt, per_eval, &s.state, &mut d_state, &mut d_flow);
        ks_state[0] = d_state.clone();
        ks_flow[0] = d_flow.clone();
        // k2, k3 at the half-step x-stages, with S advanced by the previous slope.
        let s2s: Vec<f64> = s.state.iter().zip(&ks_state[0]).map(|(x, k)| x + half_dt * k).collect();
        sensitivity_derivs(model, &ws.s2i, &ws.s2r, params, param_model_idx, t + half_dt, dt, per_eval, &s2s, &mut d_state, &mut d_flow);
        ks_state[1] = d_state.clone();
        ks_flow[1] = d_flow.clone();
        let s3s: Vec<f64> = s.state.iter().zip(&ks_state[1]).map(|(x, k)| x + half_dt * k).collect();
        sensitivity_derivs(model, &ws.s3i, &ws.s3r, params, param_model_idx, t + half_dt, dt, per_eval, &s3s, &mut d_state, &mut d_flow);
        ks_state[2] = d_state.clone();
        ks_flow[2] = d_flow.clone();
        // k4 at the full-step x-stage.
        let s4s: Vec<f64> = s.state.iter().zip(&ks_state[2]).map(|(x, k)| x + dt * k).collect();
        sensitivity_derivs(model, &ws.s4i, &ws.s4r, params, param_model_idx, t + dt, dt, per_eval, &s4s, &mut d_state, &mut d_flow);
        ks_state[3] = d_state;
        ks_flow[3] = d_flow;
        (ks_state, ks_flow)
    } else {
        (Default::default(), Default::default())
    };

    // Combine compartments. A result below zero by no more than roundoff
    // (`NEG_STATE_CLAMP_EPS`, relative to the compartment's scale) is set to 0.
    // A larger negative excursion is refused on every path; the caller's state
    // is left untouched on refusal.
    let dt6 = dt / 6.0;
    for i in 0..ni {
        ws.new_int[i] = int_vals[i] + dt6 * (ws.k1i[i] + 2.0 * ws.k2i[i] + 2.0 * ws.k3i[i] + ws.k4i[i]);
    }
    for i in 0..nr {
        ws.new_real[i] = real_vals[i] + dt6 * (ws.k1r[i] + 2.0 * ws.k2r[i] + 2.0 * ws.k3r[i] + ws.k4r[i]);
    }
    let beyond_roundoff = |new: f64, old: f64| {
        new - old.min(0.0) < -NEG_STATE_CLAMP_EPS * old.abs().max(1.0)
    };
    if let Some(i) = (0..ni).find(|&i| beyond_roundoff(ws.new_int[i], int_vals[i])) {
        return Err(SimError::OdeStepNegative {
            compartment: model.int_compartment_name(i),
            value: ws.new_int[i],
            t,
            dt,
        });
    }
    if let Some(i) = (0..nr).find(|&i| beyond_roundoff(ws.new_real[i], real_vals[i])) {
        return Err(SimError::OdeStepNegative {
            compartment: model.real_compartment_name(i),
            value: ws.new_real[i],
            t,
            dt,
        });
    }
    for i in 0..ni {
        int_vals[i] = ws.new_int[i].max(0.0);
    }
    for i in 0..nr {
        real_vals[i] = ws.new_real[i].max(0.0);
    }

    // Combine augmented flow (not clamped).
    if let Some(flow) = flow {
        for i in 0..nf {
            flow[i] += dt6 * (ws.k1f[i] + 2.0 * ws.k2f[i] + 2.0 * ws.k3f[i] + ws.k4f[i]);
        }
    }

    // Combine the sensitivity blocks (not clamped: S and acc_sens are signed).
    if let Some(s) = sens {
        let [k1, k2, k3, k4] = &ks_state;
        for k in 0..stage_state {
            s.state[k] += dt6 * (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]);
        }
        let [k1, k2, k3, k4] = &ks_flow;
        for k in 0..stage_flow {
            s.flow[k] += dt6 * (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]);
        }
    }

    Ok(())
}

/// One integrated ODE state: the integer- and real-compartment values plus the
/// cumulative per-transition flow integrals. `flow` is `∫ rate dt` accumulated
/// since the last output reset (reset to 0 at each output boundary so
/// `snapshot.flows` stays per-interval incidence — pomp's accumulator-variable
/// semantics, King et al. 2016 JSS). Compartments are kept `≥ 0` (`rk4_step`
/// refuses a step that would leave one negative beyond roundoff; DOPRI5 clamps
/// its accepted result); `flow` is not (a monotone non-decreasing accumulator
/// within an interval).
struct OdeState {
    int:  Vec<f64>,
    real: Vec<f64>,
    flow: Vec<f64>,
}

/// Advance the integrated state across one `[t, t + h_max]` boundary interval.
/// `h_max` is the raw distance to the next output / intervention / `t_end`
/// boundary (`stop.t - t`, from [`Schedule::next_stop`]); the stepper must not
/// cross it.
/// Returns the step actually taken: `Rk4Fixed` takes `min(dt, h_max)` and the
/// driver re-enters until the boundary is reached; the adaptive `Dopri5` takes
/// `≤ h_max` and is likewise re-entered. The integrators differ only behind
/// this trait, so `run_ode` does not depend on which one runs.
trait OdeStepper {
    fn advance(
        &mut self,
        model: &CompiledModel,
        params: &[f64],
        t: f64,
        h_max: f64,
        state: &mut OdeState,
        per_eval: Option<&[f64]>,
    ) -> Result<f64, SimError>;
}

/// A coarse burn-in request: take big RK4 steps of `burnin_dt` on the unscored
/// warm-up `[t_start, cond_from)`, exact `dt` on the scored window
/// `[cond_from, t_end]`. `cond_from` is the warm-up/scored split (the first
/// observation time). Threaded into the value-only [`run_ode`], the
/// deterministic ODE likelihood path (`compute_ode_loglik`); the augmented
/// gradient path ([`integrate_obs_sensitivity`]) carries the same split via
/// the same [`CoarseBurnin::nominal`] step rule.
#[derive(Debug, Clone, Copy)]
pub struct CoarseBurnin {
    pub burnin_dt: f64,
    pub cond_from: f64,
}

impl CoarseBurnin {
    /// Coarse stepping is active only when the step is larger than `dt` and
    /// there is a warm-up window to coarsen (`cond_from > t_start`). Otherwise
    /// the ordinary fine path runs, so `burnin_dt <= dt` is a no-op, not an
    /// error (the config surface rejects `burnin_dt < dt` up front).
    fn active(&self, dt: f64, t_start: f64) -> bool {
        self.burnin_dt > dt + MIN_STEP_EPS && self.cond_from > t_start
    }
    /// The region-aware nominal step at time `t`: `burnin_dt` on the unscored
    /// warm-up `[t_start, cond_from)`, `dt` once `t` reaches `cond_from`. The
    /// driver's `h_max` clip lands the last coarse step exactly on `cond_from`.
    fn nominal(&self, t: f64, dt: f64) -> f64 {
        if t < self.cond_from - MIN_STEP_EPS { self.burnin_dt } else { dt }
    }
}

/// Fixed-step classic RK4, the default integrator and the golden reference.
/// Carries `dt` (the nominal step) as the analogue of an adaptive stepper's
/// carried step guess (`Dopri5`'s `h`); one `advance` takes `min(dt, h_max)`.
///
/// `euler_flow` selects the flow-accounting scheme: when the model
/// references the step size in a rate (`Expr::Dt` / RUNTIME_DT) the augmented
/// flow has no single `dt` to thread through the stages, so those models keep
/// the first-order Euler flow; every other model gets augmented (RK4) flow.
///
/// `coarse`, when `Some` and active, makes the nominal step region-aware for
/// coarse burn-in. The `h_max` clip is unchanged, so a coarse step still
/// lands on the next boundary and never straddles one.
struct Rk4Fixed {
    dt: f64,
    euler_flow: bool,
    euler_flow_subset: Option<Vec<usize>>,
    coarse: Option<CoarseBurnin>,
    ws: Rk4Workspace,
    euler_props: Vec<f64>,
}

impl OdeStepper for Rk4Fixed {
    fn advance(
        &mut self,
        model: &CompiledModel,
        params: &[f64],
        t: f64,
        h_max: f64,
        state: &mut OdeState,
        per_eval: Option<&[f64]>,
    ) -> Result<f64, SimError> {
        let nominal = match self.coarse {
            Some(c) => c.nominal(t, self.dt),
            None => self.dt,
        };
        let h = nominal.min(h_max);

        if self.euler_flow {
            let (is, rs) = to_states(&state.int, &state.real);
            eval_propensities(model, &is, &rs, params, t, h, per_eval, &mut self.euler_props)?;
            match &self.euler_flow_subset {
                None => {
                    for (i, &p) in self.euler_props.iter().enumerate() {
                        state.flow[i] += p * h;
                    }
                }
                Some(subset) => {
                    for (k, &tr_idx) in subset.iter().enumerate() {
                        state.flow[k] += self.euler_props[tr_idx] * h;
                    }
                }
            }
            rk4_step(
                model, &mut state.int, &mut state.real, None,
                params, t, h, per_eval, None, &[], &mut self.ws,
            )?;
        } else {
            rk4_step(
                model, &mut state.int, &mut state.real, Some(&mut state.flow),
                params, t, h, per_eval, None, &[], &mut self.ws,
            )?;
        }
        Ok(h)
    }
}

// ── Adaptive Dormand–Prince RK4(5) ─────────────────────────────────────────────
//
// Canonical DOPRI5: 7-stage explicit RK with an embedded 4th-order solution for
// error estimation, and a PI step-size controller. Tableau transcribed from
// Dormand & Prince (1980), J. Comp. Appl. Math. 6(1):19–26 / Hairer, Nørsett &
// Wanner (1993) "Solving ODEs I", Table 5.2 — consistency-verified (every a-row
// sums to its c; b and b̂ each sum to 1; FSAL a[6]=b[..6]). The error is taken as
// y5−y4 directly (the b−b̂ weights are derived, not hand-transcribed). Flows ride
// as augmented state through the same stages, 5th-order, not
// error-controlled (a quadrature whose accuracy follows the state step).

/// Stage abscissae c_i.
const DP_C: [f64; 7] = [0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0];
/// Lower-triangular stage coefficients a[i][j] (j < i); unused entries are 0.
const DP_A: [[f64; 6]; 7] = [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
    [19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0],
    [9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0],
    [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0],
];
/// 5th-order solution weights b_i (the accepted step).
const DP_B: [f64; 7] =
    [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0];
/// Embedded 4th-order weights b̂_i (for the error estimate y5−y4).
const DP_BH: [f64; 7] = [
    5179.0 / 57600.0, 0.0, 7571.0 / 16695.0, 393.0 / 640.0,
    -92097.0 / 339200.0, 187.0 / 2100.0, 1.0 / 40.0,
];

// PI step-size controller (Gustafsson) with the standard DOPRI5 defaults
// (Hairer, Nørsett & Wanner §II.4). These affect efficiency (the step
// sequence), not correctness: the error control bounds accuracy regardless.
const DP_SAFETY: f64 = 0.9;
const DP_ALPHA: f64 = 0.7 / 5.0; // err exponent (k = embedded order + 1 = 5)
const DP_BETA: f64 = 0.4 / 5.0;  // PI memory exponent on the previous error
const DP_FACMIN: f64 = 0.2;      // shrink no more than 5× per step
const DP_FACMAX: f64 = 5.0;      // grow   no more than 5× per step
const DP_MAX_REJECTIONS: u32 = 10;

/// Default adaptive tolerances when the model and the CLI specify none. The
/// calibration against fine-`dt` RK4 is `tests/rk45_tolerance_calibration.rs`;
/// the rationale and a comparison with other ODE software are in
/// `docs/dev/notes/2026-06-16-deterministic-ode-integration.md`.
pub const DEFAULT_ATOL: f64 = 1e-8;
pub const DEFAULT_RTOL: f64 = 1e-6;

struct Dopri5Workspace {
    ki: [Vec<f64>; 7],
    kr: [Vec<f64>; 7],
    kf: [Vec<f64>; 7],
    si: Vec<f64>,
    sr: Vec<f64>,
    y5_int: Vec<f64>,
    y5_real: Vec<f64>,
    flow_inc: Vec<f64>,
    eval: OdeEvalWorkspace,
}

impl Dopri5Workspace {
    fn new(model: &CompiledModel, ni: usize, nr: usize, flow_subset: Option<&[usize]>) -> Self {
        let eval = OdeEvalWorkspace::new(model, ni, nr, flow_subset);
        let nf = eval.plan.n_tracked_flows;
        Dopri5Workspace {
            ki: std::array::from_fn(|_| vec![0.0; ni]),
            kr: std::array::from_fn(|_| vec![0.0; nr]),
            kf: std::array::from_fn(|_| vec![0.0; nf]),
            si: vec![0.0; ni],
            sr: vec![0.0; nr],
            y5_int: vec![0.0; ni],
            y5_real: vec![0.0; nr],
            flow_inc: vec![0.0; nf],
            eval,
        }
    }
}

/// Adaptive Dormand–Prince RK4(5) integrator. `h` is the controller's carried
/// next-step guess (clipped to `h_max` each `advance`); the driver re-enters
/// until the boundary is reached. Opt-in (`integrator = "rk45"`); capability-
/// gated out of `Expr::Dt` / RUNTIME_DT models (no single fixed step).
struct Dopri5 {
    atol: f64,
    rtol: f64,
    h: f64,
    err_prev: f64,
    h_min: f64,
    ws: Dopri5Workspace,
}

impl Dopri5 {
    fn new(
        model: &CompiledModel,
        ni: usize,
        nr: usize,
        flow_subset: Option<&[usize]>,
        atol: f64,
        rtol: f64,
        cfg: &OdeConfig,
    ) -> Self {
        let span = (cfg.t_end - cfg.t_start).abs().max(1.0);
        Dopri5 {
            atol,
            rtol,
            // Initial step guess = the nominal dt (a good seed; the controller
            // adapts immediately, rejecting+shrinking if it overshoots tolerance).
            h: if cfg.dt.is_finite() && cfg.dt > 0.0 { cfg.dt } else { span },
            err_prev: 1.0,
            h_min: 1e-10 * span,
            ws: Dopri5Workspace::new(model, ni, nr, flow_subset),
        }
    }
}

/// One trial DOPRI5 step of size `h` from `state` at `t`. Writes proposed
/// `(y5_int, y5_real, flow_inc)` into `ws` and returns the scaled error norm.
/// Does not mutate `state`.
#[allow(clippy::too_many_arguments)]
fn dopri5_try_step(
    model: &CompiledModel,
    params: &[f64],
    t: f64,
    h: f64,
    state: &OdeState,
    atol: f64,
    rtol: f64,
    per_eval: Option<&[f64]>,
    ws: &mut Dopri5Workspace,
) -> Result<f64, SimError> {
    let (ni, nr, nf) = (state.int.len(), state.real.len(), state.flow.len());

    for i in 0..7 {
        ws.si.copy_from_slice(&state.int);
        ws.sr.copy_from_slice(&state.real);
        for j in 0..i {
            let a = DP_A[i][j];
            if a != 0.0 {
                let ha = h * a;
                let kj_i = &ws.ki[j];
                let kj_r = &ws.kr[j];
                for m in 0..ni { ws.si[m] += ha * kj_i[m]; }
                for m in 0..nr { ws.sr[m] += ha * kj_r[m]; }
            }
        }
        ode_derivs(
            model, &ws.si, &ws.sr, params, t + DP_C[i] * h, h, per_eval,
            &mut ws.ki[i], &mut ws.kr[i], &mut ws.kf[i], &mut ws.eval,
        )?;
    }

    let mut err_sq = 0.0f64;
    let n = ni + nr;

    for m in 0..ni {
        let (mut s5, mut s4) = (0.0, 0.0);
        for i in 0..7 { s5 += DP_B[i] * ws.ki[i][m]; s4 += DP_BH[i] * ws.ki[i][m]; }
        let y5 = state.int[m] + h * s5;
        let y4 = state.int[m] + h * s4;
        let sc = atol + rtol * state.int[m].abs().max(y5.abs());
        err_sq += ((y5 - y4) / sc).powi(2);
        ws.y5_int[m] = y5.max(0.0);
    }
    for m in 0..nr {
        let (mut s5, mut s4) = (0.0, 0.0);
        for i in 0..7 { s5 += DP_B[i] * ws.kr[i][m]; s4 += DP_BH[i] * ws.kr[i][m]; }
        let y5 = state.real[m] + h * s5;
        let y4 = state.real[m] + h * s4;
        let sc = atol + rtol * state.real[m].abs().max(y5.abs());
        err_sq += ((y5 - y4) / sc).powi(2);
        ws.y5_real[m] = y5.max(0.0);
    }
    for m in 0..nf {
        let mut s5 = 0.0;
        for i in 0..7 { s5 += DP_B[i] * ws.kf[i][m]; }
        ws.flow_inc[m] = h * s5;
    }

    let err = if n > 0 { (err_sq / n as f64).sqrt() } else { 0.0 };
    Ok(err)
}

impl OdeStepper for Dopri5 {
    fn advance(
        &mut self,
        model: &CompiledModel,
        params: &[f64],
        t: f64,
        h_max: f64,
        state: &mut OdeState,
        per_eval: Option<&[f64]>,
    ) -> Result<f64, SimError> {
        let mut h = self.h.min(h_max);
        if h.is_nan() || h <= 0.0 { h = h_max; }
        let mut rejections = 0u32;
        loop {
            let err = dopri5_try_step(
                model, params, t, h, state, self.atol, self.rtol, per_eval, &mut self.ws,
            )?;
            if err <= 1.0 {
                state.int.copy_from_slice(&self.ws.y5_int);
                state.real.copy_from_slice(&self.ws.y5_real);
                for m in 0..state.flow.len() { state.flow[m] += self.ws.flow_inc[m]; }
                let e = err.max(1e-10);
                let fac = DP_SAFETY * e.powf(-DP_ALPHA) * self.err_prev.powf(DP_BETA);
                self.h = h * fac.clamp(DP_FACMIN, DP_FACMAX);
                self.err_prev = err.max(1e-4);
                return Ok(h);
            }
            rejections += 1;
            if rejections > DP_MAX_REJECTIONS {
                return Err(SimError::Validation(format!(
                    "rk45: step rejected {DP_MAX_REJECTIONS}+ times at t={t} (h={h:.3e}); \
                     the model may be too stiff for the explicit DOPRI5 integrator — \
                     use integrator = \"rk4\" with a fine dt, or loosen atol/rtol"
                )));
            }
            let e = err.max(1e-10);
            h *= (DP_SAFETY * e.powf(-DP_ALPHA)).clamp(DP_FACMIN, 1.0);
            if h < self.h_min {
                return Err(SimError::Validation(format!(
                    "rk45: step-size underflow at t={t} (h={h:.3e} < h_min={:.3e}); cannot \
                     meet (atol={}, rtol={}) — loosen tolerances or use integrator = \"rk4\"",
                    self.h_min, self.atol, self.rtol
                )));
            }
        }
    }
}

/// Convert (int_vals, real_vals) floats to the (IntState, RealState) used by
/// the intervention machinery and output snapshots.
fn to_states(int_vals: &[f64], real_vals: &[f64]) -> (IntState, RealState) {
    let int_s = IntState::from_vec(int_vals.iter().map(|&x| x.max(0.0).round() as i64).collect());
    let real_s = RealState::from_vec(real_vals.to_vec());
    (int_s, real_s)
}

/// Deterministic ODE integration.
///
/// `tick` is an optional per-timestep progress callback, called once at the
/// top of each step with the current time `t`. ODE has no RNG, so the tick
/// trivially cannot perturb the trajectory; `None` and `Some(..)` produce
/// byte-identical output (asserted in tests/progress_tick_invariance.rs).
pub fn run_ode(
    model: &CompiledModel,
    params: &[f64],
    cfg: &OdeConfig,
    tick: Option<&mut dyn FnMut(f64)>,
    coarse: Option<CoarseBurnin>,
) -> Result<Trajectory, SimError> {
    let mut traj = Trajectory::new();
    traj.flow_origin = Some(cfg.t_start);
    let has_derived = !model.resolved.derived_compartments.is_empty();
    run_ode_with_sink(model, params, cfg, tick, coarse, None, |ot, int, real, flow| {
        let (is, rs) = to_states(int, real);
        if has_derived {
            // Evaluate derived compartments on the exact unrounded f64 ODE
            // state rather than the rounded IntState snapshot.
            let vals = model.eval_derived_row(&is, &rs, Some(int), params, ot, cfg.dt);
            traj.derived_values.push(vals);
        }
        traj.push(Snapshot {
            t: ot,
            int_state: is,
            real_state: rs,
            flows: Flows::Real(flow.to_vec()),
        });
        ControlFlow::Continue(())
    })?;
    if has_derived {
        traj.derived_diagnostics = model.build_derived_diagnostics(&traj);
    }
    Ok(traj)
}

/// Core ODE driver shared by [`run_ode`] (trajectory materialization) and
/// `inference::ode_loglik::walk_ode_observations` (streaming likelihood
/// accumulation without per-snapshot `Snapshot`/`Vec` allocations).
///
/// When `flow_subset` is `Some(indices)`, only the listed transition indices
/// have their flow integrals tracked and passed to `on_output` (at position `k`
/// for `indices[k]`), avoiding per-stage RK4 flow-combination work on
/// unobserved transitions. When `None`, every transition flow `0..n_transitions`
/// is tracked.
///
/// Calls `on_output(t, int_vals, real_vals, flow)` at every scheduled output
/// boundary (including `t_start` when due). Returning `ControlFlow::Break(())`
/// stops integration immediately after that boundary.
pub(crate) fn run_ode_with_sink<F>(
    model: &CompiledModel,
    params: &[f64],
    cfg: &OdeConfig,
    mut tick: Option<&mut dyn FnMut(f64)>,
    coarse: Option<CoarseBurnin>,
    flow_subset: Option<&[usize]>,
    mut on_output: F,
) -> Result<(), SimError>
where
    F: FnMut(f64, &[f64], &[f64], &[f64]) -> ControlFlow<()>,
{
    model.validate_schedule(cfg.dt, params, cfg.t_start, crate::effect_plan::FireClock::Exact)?;

    let per_eval: Option<Vec<f64>> =
        crate::resolved_expr::stage_per_eval(model, params, cfg.t_start, cfg.dt);

    let (int_s0, real_s0) = model.initial_state_continuous(params)?;
    let ni = int_s0.len();
    let nr = real_s0.len();
    let n_transitions = model.model.transitions.len();
    let n_tracked_flows = flow_subset.map_or(n_transitions, |s| s.len());
    let mut state = OdeState {
        int:  int_s0,
        real: real_s0,
        flow: vec![0.0; n_tracked_flows],
    };

    let plan = crate::effect_plan::EffectPlan::build(
        model, params, cfg.t_start, cfg.t_end,
        crate::effect_plan::FireClock::Exact, crate::effect_plan::Origin::Init,
    )?;
    crate::effects::apply_origin_batch(
        model, &plan,
        &mut crate::effects::ContinuousArena { int: &mut state.int, real: &mut state.real, sens: None },
        params, cfg.t_start, cfg.dt,
        |a, ivs| crate::effects::apply_interventions_continuous(
            model, ivs, a, params, cfg.t_start, cfg.dt,
        ),
    )?;
    refuse_negative_start(model, &state.int, cfg.t_start)?;

    let use_coarse = coarse.is_some_and(|c| c.active(cfg.dt, cfg.t_start));
    if use_coarse {
        if model.model.balance.is_some() {
            return Err(SimError::Validation(
                "coarse burn-in (burnin_dt) is not supported for a model with a \
                 `balance {}` block: population balance is applied every substep, so a \
                 coarse warm-up step would change how often it fires. Remove burnin_dt \
                 (or use the fine step) for this model."
                    .to_string(),
            ));
        }
        if model.model.interventions.iter().any(|i| i.kind.is_event()) {
            return Err(SimError::Validation(
                "coarse burn-in (burnin_dt) is not supported for a model with `events {}`: \
                 an event fires every substep, so a coarse warm-up step would change how \
                 often it fires. Remove burnin_dt (or use the fine step) for this model."
                    .to_string(),
            ));
        }
    }

    let output_times = OutputTimes::from_model(model)?;
    let output_times = match coarse {
        Some(c) if use_coarse => output_times.retained_from(c.cond_from - OBS_COINCIDENCE_EPS),
        _ => output_times,
    };

    let schedule = Schedule::exact_forward(cfg.dt, cfg.t_end, output_times, plan.effect_times());
    let mut cursor = Cursor::default();

    let euler_flow = model
        .required_capabilities()
        .contains(crate::Capabilities::RUNTIME_DT);

    let mut stepper: Box<dyn OdeStepper> = match &model.model.simulation.integrator {
        ir::model::Integrator::Rk4 => Box::new(Rk4Fixed {
            dt: cfg.dt,
            euler_flow,
            euler_flow_subset: if euler_flow { flow_subset.map(|s| s.to_vec()) } else { None },
            coarse: if use_coarse { coarse } else { None },
            ws: Rk4Workspace::new(model, ni, nr, if euler_flow { Some(&[]) } else { flow_subset }),
            euler_props: if euler_flow { Vec::with_capacity(n_transitions) } else { Vec::new() },
        }),
        ir::model::Integrator::Rk45 { atol, rtol } => {
            if use_coarse {
                return Err(SimError::Validation(
                    "coarse burn-in (burnin_dt) requires the fixed-step rk4 integrator: \
                     an adaptive rk45 step has no fixed step size to coarsen — use \
                     integrator = rk4.".to_string(),
                ));
            }
            if euler_flow {
                return Err(SimError::Validation(
                    "integrator = rk45 cannot run a model that references `dt` in a \
                     rate (Expr::Dt): adaptive stepping has no fixed step size — use \
                     integrator = rk4.".to_string(),
                ));
            }
            let atol = atol.unwrap_or(DEFAULT_ATOL);
            let rtol = rtol.unwrap_or(DEFAULT_RTOL);
            Box::new(Dopri5::new(model, ni, nr, flow_subset, atol, rtol, cfg))
        }
    };

    let mut t = cfg.t_start;
    let mut stopped = false;

    if schedule.output_due_at(&cursor, t) {
        if on_output(t, &state.int, &state.real, &state.flow).is_break() {
            return Ok(());
        }
        state.flow.fill(0.0);
        cursor.pass_output();
    }

    while let Some(stop) = schedule.next_stop(&cursor, t) {
        if let Some(cb) = tick.as_deref_mut() { cb(t); }

        let h_max = stop.t - t;
        if h_max > MIN_STEP_EPS {
            t += stepper.advance(model, params, t, h_max, &mut state, per_eval.as_deref())?;
            continue;
        }

        schedule.arrive(
            &mut cursor,
            &stop,
            t,
            &mut state,
            |st, bt, effect_idx| {
                let mut batch = crate::schedule::EffectBatch::default();
                crate::effects::split_due_batch(model, plan.batch(effect_idx), &mut batch);
                let mut arena = crate::effects::ContinuousArena {
                    int: &mut st.int, real: &mut st.real, sens: None,
                };
                crate::effects::apply_event_phases(
                    model, &batch.event_idx, &mut arena, params, bt, cfg.dt, None,
                )?;
                crate::effects::apply_interventions_continuous(
                    model, &batch.intervention_idx, &mut arena, params, bt, cfg.dt,
                )
            },
            |st, ot| {
                if !stopped && on_output(ot, &st.int, &st.real, &st.flow).is_break() {
                    stopped = true;
                }
                st.flow.fill(0.0);
            },
        )?;

        if stopped || stop.is_end() { break; }
    }

    if !stopped {
        schedule.drain_outputs(&mut cursor, f64::INFINITY, |ot| {
            if !stopped && on_output(ot, &state.int, &state.real, &state.flow).is_break() {
                stopped = true;
            }
            state.flow.fill(0.0);
        });
    }

    Ok(())
}

/// One observation time's continuous state and forward sensitivities, recorded
/// by [`integrate_obs_sensitivity`] for the ODE gradient scorer (`det_grad`).
/// This is the sensitivity analogue of a `compute_ode_loglik` snapshot: it
/// carries the unrounded f64 state (prevalence is scored continuous) plus the two
/// sensitivity blocks the chain rule consumes — `state_sens` for `Prevalence`
/// streams, `inc_sens` for `Incidence` streams.
pub(crate) struct ObsSensitivity {
    pub t: f64,
    /// Continuous int-compartment state `x(t)` (unrounded).
    pub counts: Vec<f64>,
    /// Real-compartment state.
    pub real: Vec<f64>,
    /// `S = ∂counts/∂θ` at this obs time (`n_int × d`, row-major).
    pub state_sens: Vec<f64>,
    /// Per-transition cumulative flow since the previous obs time (`n_tr`) — the
    /// incidence over this observation interval (pomp accumulator semantics).
    pub inc: Vec<f64>,
    /// `∂inc/∂θ` (`n_tr × d`, row-major) — the incidence sensitivity over this
    /// interval, folded per stream by the scorer.
    pub inc_sens: Vec<f64>,
}

/// The augmented state carried through the boundary walk: the value `OdeState`
/// plus its forward sensitivities. Generic parameter `S` of [`Schedule::arrive`]
/// is instantiated at this type, so the shared boundary logic (effects-then-output
/// ordering, coincident batching, terminal drain) is reused unchanged while the
/// closures add the sensitivity behavior.
struct AugState {
    ode: OdeState,
    sens: Sens,
}

/// Drive the fixed-step RK4 integration carrying the augmented `(x, flow, S,
/// acc_sens)` system, recording the continuous state and forward sensitivities at
/// each observation time. The integration half of `det_grad`: the returned
/// records feed the obs-score chain rule (a separate step).
///
/// Routes every boundary decision through the shared `Schedule`
/// (`next_stop` / `arrive` / `MIN_STEP_EPS`) exactly as `run_ode` does; only the
/// per-step dynamics (`rk4_step` with sensitivity) and the per-boundary recording
/// differ. Scores on the output grid (obs times must coincide with output
/// snapshots), matching `compute_ode_loglik`, so the two remain reconcilable.
///
/// `state_sens_0` is the `S(t_start) = ∂(initial_state)/∂θ` seed (`ic_grad`):
/// zero for a parameter that does not enter an initial condition, nonzero
/// for one that does. Passed in (not derived here) so the seed computation is
/// a separate, independently tested concern.
///
/// Refuses an adaptive integrator and a `dt`-in-rate (RUNTIME_DT) model:
/// neither has a defined fixed-step forward sensitivity. Scheduled effects
/// are applied with their sensitivity jump; which effects the jump is defined
/// for is the gradient capability gate's question, answered before this runs
/// (`preflight_gradient_ode`), so an effect this function cannot carry is an
/// internal error here, never a silent omission.
///
/// `burnin_dt` is the coarse RK4 step for the *unscored* warm-up
/// `[t_start, first_obs)`: when `burnin_dt > cfg.dt` the
/// integrator takes big steps there (state and sensitivity together, so the
/// gradient stays consistent with the coarsely-computed value) and clips onto
/// `first_obs`, then integrates the scored window at the exact `cfg.dt`. The
/// dense burn-in output boundaries are dropped from the schedule so a coarse step
/// is not clipped back to the fine grid, which is sound because no obs lies
/// before `first_obs`. `burnin_dt <= cfg.dt` (or no warm-up region) ⇒ exactly
/// the fine-step path.
pub(crate) fn integrate_obs_sensitivity(
    model: &CompiledModel,
    params: &[f64],
    param_model_idx: &[usize],
    state_sens_0: &[f64],
    cfg: &OdeConfig,
    obs_times: &[f64],
    burnin_dt: f64,
) -> Result<Vec<ObsSensitivity>, SimError> {
    let d = param_model_idx.len();
    let n_tr = model.model.transitions.len();

    model.validate_schedule(cfg.dt, params, cfg.t_start, crate::effect_plan::FireClock::Exact)?;

    // Fixed-step RK4 only. An adaptive integrator sizes steps from the state
    // error alone (S under-resolved) and its step sequence is discontinuous in θ
    // (loglik only piecewise-smooth), so value and gradient would disagree
    // without any error.
    if !matches!(model.model.simulation.integrator, ir::model::Integrator::Rk4) {
        return Err(SimError::Validation(
            "ODE gradient (nl-lbfgs) requires integrator = rk4 (fixed step); an adaptive \
             integrator (rk45) is refused — its step sequence is discontinuous in θ, \
             breaking the forward-sensitivity/loglik consistency the gradient method needs \
             (gh#275 §1c)"
                .to_string(),
        ));
    }
    // A `dt`-in-rate model keeps the first-order Euler flow, which has no
    // augmented sensitivity; refuse rather than emit an inconsistent gradient.
    if model.required_capabilities().contains(crate::Capabilities::RUNTIME_DT) {
        return Err(SimError::Validation(
            "ODE gradient (nl-lbfgs) cannot differentiate a model that references `dt` in a \
             rate (Expr::Dt): its flow uses the first-order Euler scheme, which carries \
             no augmented sensitivity (gh#275 §1c)"
                .to_string(),
        ));
    }

    let per_eval: Option<Vec<f64>> =
        crate::resolved_expr::stage_per_eval(model, params, cfg.t_start, cfg.dt);
    // Continuous (un-rounded) initial state: the ODE gradient path must start
    // from the smooth initial value so value and forward-sensitivity are
    // consistent in θ (see `CompiledModel::initial_state_continuous`).
    let (int_s0, real_s0) = model.initial_state_continuous(params)?;
    let ni = int_s0.len();
    debug_assert_eq!(
        state_sens_0.len(),
        ni * d,
        "S(t_start) seed must be n_int × d"
    );

    let mut st = AugState {
        ode: OdeState {
            int: int_s0,
            real: real_s0,
            flow: vec![0.0; n_tr],
        },
        sens: Sens {
            state: state_sens_0.to_vec(),
            flow: vec![0.0; n_tr * d],
        },
    };

    // Coarse burn-in: the warm-up/scored split is the first observation. Active
    // only when `burnin_dt > cfg.dt` and there is a warm-up window
    // (`cond_from > t_start`); otherwise this is the ordinary fine path. The
    // step rule is the same `CoarseBurnin` the value path (`run_ode`) uses.
    let coarse = CoarseBurnin {
        burnin_dt,
        cond_from: obs_times.first().copied().unwrap_or(cfg.t_start),
    };
    let use_coarse = coarse.active(cfg.dt, cfg.t_start);

    let output_times = OutputTimes::from_model(model)?;
    let output_times = if use_coarse {
        // Drop the dense unscored burn-in output boundaries so a coarse step runs
        // to `cond_from` instead of being clipped to the fine output grid. Neutral
        // for scoring (no obs before `cond_from`; the incidence those boundaries
        // accumulate is additive).
        output_times.retained_from(coarse.cond_from - OBS_COINCIDENCE_EPS)
    } else {
        output_times
    };
    // Scheduled effects. The same plan `run_ode` builds, applied at the same
    // instants through the same two passes (`apply_event_phases`, then the
    // sequential interventions) on the same continuous arena, here carrying
    // the sensitivities, so each state jump `x⁺ = Φ(x⁻, θ)` is applied together
    // with its derivative `S⁺ = ∂Φ/∂x·S⁻ + ∂Φ/∂θ` (`effects::SensBlock`). The
    // effect instants are boundaries of the `Schedule` below, so the RK4 step
    // is split exactly at each one: the value and the sensitivity cross the
    // jump at the same substep boundary, and `S` stays the exact derivative of
    // the discrete computation the likelihood uses. Which effects the
    // sensitivity can cross is the gradient capability gate's question
    // (`preflight_gradient_ode`), answered before this runs.
    let plan = crate::effect_plan::EffectPlan::build(
        model, params, cfg.t_start, cfg.t_end,
        crate::effect_plan::FireClock::Exact, crate::effect_plan::Origin::Init,
    )?;
    // Mirror `run_ode`: a coarse warm-up is refused for a model with `events {}`
    // (it never reaches here from `nl-lbfgs`, which passes `burnin_dt = dt`).
    if use_coarse && model.model.interventions.iter().any(|i| i.kind.is_event()) {
        return Err(SimError::Validation(
            "coarse burn-in (burnin_dt) is not supported for a model with `events {}`: \
             an event fires every substep, so a coarse warm-up step would change how \
             often it fires. Remove burnin_dt (or use the fine step) for this model."
                .to_string(),
        ));
    }
    // The effects at t_start apply to the starting state and its seed, before
    // the t_start row is recorded, as in `run_ode`.
    crate::effects::apply_origin_batch(
        model, &plan,
        &mut crate::effects::ContinuousArena {
            int: &mut st.ode.int,
            real: &mut st.ode.real,
            sens: Some(crate::effects::SensBlock { state: &mut st.sens.state, param_model_idx }),
        },
        params, cfg.t_start, cfg.dt,
        |a, ivs| crate::effects::apply_interventions_continuous(
            model, ivs, a, params, cfg.t_start, cfg.dt,
        ),
    )?;
    refuse_negative_start(model, &st.ode.int, cfg.t_start)?;
    let schedule = Schedule::exact_forward(cfg.dt, cfg.t_end, output_times, plan.effect_times());
    let mut cursor = Cursor::default();

    // Running incidence (and its sensitivity) accumulated across output snapshots
    // since the previous obs time — reset per obs, exactly as `compute_ode_loglik`
    // bridges a fine output grid to a sparse obs grid.
    //
    // This is the blanket per-transition tally over each union observation
    // interval, the recorder's analogue of the value path's `cum_flows`. It is
    // not per-stream: the integrator knows transitions, not observation streams,
    // and per-stream binning needs the obs model's slot map and cadence. The
    // consumer (`MultiStreamObsModel::ode_loglik_and_grad`) folds these into its
    // per-stream `acc` / `acc_sens` and resets them on each stream's own schedule.
    let mut cum_flow = vec![0.0; n_tr];
    let mut cum_flow_sens = vec![0.0; n_tr * d];
    let mut records = Vec::with_capacity(obs_times.len());
    let mut next_obs = 0usize;
    let n_obs = obs_times.len();

    // Record the current boundary as an obs time if it matches, then reset the
    // running incidence. Returns whether an obs was recorded (for the overshoot
    // check). `t` is the boundary time; `st`/`cum_*` are read at their post-effect,
    // post-output-reset values.
    //
    // The blanket zeroing here closes a union observation interval, so `rec.inc` is
    // "flow since the previous union obs time" for every transition. Which of those
    // intervals a given stream is scored against is the consumer's per-stream `acc`;
    // do not make this reset stream-aware.
    let try_record = |t: f64,
                          st: &AugState,
                          cum_flow: &mut [f64],
                          cum_flow_sens: &mut [f64],
                          records: &mut Vec<ObsSensitivity>,
                          next_obs: &mut usize|
     -> bool {
        if *next_obs < n_obs && (t - obs_times[*next_obs]).abs() < OBS_COINCIDENCE_EPS {
            records.push(ObsSensitivity {
                t,
                counts: st.ode.int.clone(),
                real: st.ode.real.clone(),
                state_sens: st.sens.state.clone(),
                inc: cum_flow.to_vec(),
                inc_sens: cum_flow_sens.to_vec(),
            });
            cum_flow.fill(0.0);
            cum_flow_sens.fill(0.0);
            *next_obs += 1;
            true
        } else {
            false
        }
    };

    let mut t = cfg.t_start;
    let mut rk4_ws = Rk4Workspace::new(model, ni, st.ode.real.len(), None);

    // Initial boundary at t_start (zero incidence). Mirror run_ode's cursor
    // management: record-if-obs, then pass the output so the walk is aligned.
    if schedule.output_due_at(&cursor, t) {
        try_record(t, &st, &mut cum_flow, &mut cum_flow_sens, &mut records, &mut next_obs);
        cursor.pass_output();
        if n_obs > 0 && next_obs == n_obs {
            return Ok(records);
        }
    }

    while let Some(stop) = schedule.next_stop(&cursor, t) {
        let h_max = stop.t - t;
        if h_max > MIN_STEP_EPS {
            let nominal = if use_coarse { coarse.nominal(t, cfg.dt) } else { cfg.dt };
            let h = nominal.min(h_max);
            rk4_step(
                model,
                &mut st.ode.int,
                &mut st.ode.real,
                Some(&mut st.ode.flow),
                params,
                t,
                h,
                per_eval.as_deref(),
                Some(&mut st.sens),
                param_model_idx,
                &mut rk4_ws,
            )?;
            t += h;
            continue;
        }

        schedule.arrive(
            &mut cursor,
            &stop,
            t,
            &mut st,
            |st, bt, effect_idx| {
                let mut batch = crate::schedule::EffectBatch::default();
                crate::effects::split_due_batch(model, plan.batch(effect_idx), &mut batch);
                let mut arena = crate::effects::ContinuousArena {
                    int: &mut st.ode.int,
                    real: &mut st.ode.real,
                    sens: Some(crate::effects::SensBlock {
                        state: &mut st.sens.state,
                        param_model_idx,
                    }),
                };
                crate::effects::apply_event_phases(
                    model, &batch.event_idx, &mut arena, params, bt, cfg.dt, None,
                )?;
                crate::effects::apply_interventions_continuous(
                    model, &batch.intervention_idx, &mut arena, params, bt, cfg.dt,
                )
            },
            |st, _ot| {
                for i in 0..n_tr {
                    cum_flow[i] += st.ode.flow[i];
                }
                for k in 0..n_tr * d {
                    cum_flow_sens[k] += st.sens.flow[k];
                }
                st.ode.flow.fill(0.0);
                st.sens.flow.fill(0.0);
            },
        )?;

        let recorded = try_record(
            t,
            &st,
            &mut cum_flow,
            &mut cum_flow_sens,
            &mut records,
            &mut next_obs,
        );
        if !recorded && next_obs < n_obs && t > obs_times[next_obs] + OBS_COINCIDENCE_EPS {
            return Err(SimError::Validation(format!(
                "ODE output grid has no snapshot at obs time {} (integration reached \
                 t = {} without landing on it); the [output] schedule must include \
                 every observation time (gh#275 scores on the output grid)",
                obs_times[next_obs], t
            )));
        }

        if (n_obs > 0 && next_obs == n_obs) || stop.is_end() {
            break;
        }
    }

    if next_obs < n_obs {
        return Err(SimError::Validation(format!(
            "ODE trajectory ended at t = {} before reaching obs time {}; simulate.to \
             must extend at least to the last obs time",
            t, obs_times[next_obs]
        )));
    }

    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ir::deriv::DerivEntry;
    use ir::expr::Expr;

    /// Load the `pure_death` golden and hand-set its θ- and state-gradients so the
    /// sensitivity spine has a `rate_grad` (`∂rate/∂mu`) and a `rate_state_grad`
    /// (`∂rate/∂N`) to consume. `pure_death` is the ideal oracle: one compartment
    /// `N`, one parameter `mu`, one transition `N →∅` at rate `mu·N`, so
    /// `dN/dt = -mu·N`, `N(t) = N0·e^{-mu·t}`, and `∂N/∂mu = -t·N(t)` in closed
    /// form — with the two Jacobians `∂rate/∂mu = N` and `∂rate/∂N = mu` equally
    /// trivial. The test hand-installs them, so it checks the Rust sensitivity
    /// assembly independently of the compiler's emission.
    fn compiled_pure_death() -> CompiledModel {
        let mut model = load_golden("pure_death");
        let death = &mut model.transitions[0];
        // ∂(mu·N)/∂mu = N  (a Pop leaf — the param-keyed rate_grad, J_θ).
        death
            .rate_grad
            .insert("mu".to_string(), DerivEntry::Grad(Expr::pop("N")));
        // ∂(mu·N)/∂N = mu  (a Param leaf — the compartment-keyed rate_state_grad,
        // J_x — resolved through the CompGradMap compartment resolver).
        death
            .rate_state_grad
            .0
            .insert("N".to_string(), DerivEntry::Grad(Expr::param("mu")));
        CompiledModel::new(model).expect("pure_death with hand-set grads must compile")
    }

    /// `two_state`: A⇌B reversible linear reaction — forward `alpha·A`, backward
    /// `beta_r·B` — hand-set with its (trivial, linear) θ- and state-gradients.
    /// Unlike `pure_death` this has `d=2` parameters over `ni=2` compartments with
    /// genuine off-diagonal coupling (the forward transition moves mass A→B, so
    /// `∂B/∂alpha ≠ 0` even though `alpha` enters only the A-rate), so it exercises
    /// the row-major `s[comp*d + param]` indexing a `d=1` oracle cannot.
    fn compiled_two_state() -> CompiledModel {
        let mut model = load_golden("two_state");
        for tr in &mut model.transitions {
            match tr.name.as_str() {
                "forward" => {
                    // rate = alpha·A
                    tr.rate_grad
                        .insert("alpha".to_string(), DerivEntry::Grad(Expr::pop("A")));
                    tr.rate_state_grad
                        .0
                        .insert("A".to_string(), DerivEntry::Grad(Expr::param("alpha")));
                }
                "backward" => {
                    // rate = beta_r·B
                    tr.rate_grad
                        .insert("beta_r".to_string(), DerivEntry::Grad(Expr::pop("B")));
                    tr.rate_state_grad
                        .0
                        .insert("B".to_string(), DerivEntry::Grad(Expr::param("beta_r")));
                }
                other => panic!("unexpected two_state transition {other}"),
            }
        }
        CompiledModel::new(model).expect("two_state with hand-set grads must compile")
    }

    /// `pure_death` rewired to a constant-rate outflow: `rate = mu` (independent of
    /// its source compartment `N`), so `dN/dt = -mu` and `N(t) = N0 - mu·t` crosses
    /// zero at `t = N0/mu`. Unlike the self-limiting `mu·N` (whose RK4 stability
    /// polynomial `R(z)` is positive for every real `z`, so it never goes negative),
    /// a zeroth-order outflow overshoots below zero under a step larger than the
    /// compartment can supply, the canonical trigger for the negative-excursion
    /// refusal in `rk4_step`. Clamping the value to zero would not be modelled
    /// by the forward sensitivity `S`, so past the crossing `(value, gradient)`
    /// would be inconsistent.
    fn compiled_constant_drain() -> CompiledModel {
        let mut model = load_golden("pure_death");
        let death = &mut model.transitions[0];
        death.rate = Expr::param("mu");
        death.rate_grad.clear();
        death.rate_grad.insert("mu".to_string(), DerivEntry::Grad(Expr::const_(1.0)));
        death.rate_state_grad.0.clear(); // ∂(mu)/∂N = 0
        CompiledModel::new(model).expect("constant-drain pure_death must compile")
    }

    /// A step that drives a compartment meaningfully below zero is refused on
    /// both paths. `dN/dt = -mu` with `mu = 1`, `N0 = 100`, one step of
    /// `dt = 200` drives `N` to `100 - 200 = -100`. Clamping it to 0 would leave
    /// the outflow's destination holding the full 200, so the step would add
    /// people (gh#1263); on the gradient path it would also leave the
    /// sensitivity `S = ∂N/∂mu` on its unclamped slope, so `(value, gradient)`
    /// would disagree. The refusal is a per-θ condition (`!is_structural()`), so
    /// a fit rejects the θ rather than aborting, and it names the compartment,
    /// the time and the step.
    #[test]
    fn rk4_step_refuses_a_negative_excursion_on_both_paths() {
        let cm = compiled_constant_drain();
        let mu_idx = cm.model.parameters.iter().position(|p| p.name == "mu").unwrap();
        let mut params = vec![0.0; cm.model.parameters.len()];
        params[mu_idx] = 1.0;
        let pmi = [mu_idx];
        let nf = cm.model.transitions.len();

        // Gradient path: refused.
        let mut int = vec![100.0];
        let mut real: Vec<f64> = vec![];
        let mut flow = vec![0.0; nf];
        let mut sens =
            Sens { state: vec![0.0; int.len() * pmi.len()], flow: vec![0.0; nf * pmi.len()] };
        let mut ws = Rk4Workspace::new(&cm, int.len(), real.len(), None);
        let res = rk4_step(
            &cm, &mut int, &mut real, Some(&mut flow), &params, 0.0, 200.0, None,
            Some(&mut sens), &pmi, &mut ws,
        );
        assert!(
            res.is_err(),
            "a gradient step that clamps N negative must be refused (value/gradient \
             would be inconsistent), got Ok with N = {}",
            int[0]
        );

        // Value-only path (forward simulate, `mh`, NLopt, profile):
        // refused the same way, with the compartment, time and step named.
        let mut int2 = vec![100.0];
        let mut real2: Vec<f64> = vec![];
        let mut flow2 = vec![0.0; nf];
        let res2 = rk4_step(
            &cm, &mut int2, &mut real2, Some(&mut flow2), &params, 3.0, 200.0, None, None, &[], &mut ws,
        );
        match res2 {
            Err(e @ SimError::OdeStepNegative { .. }) => {
                let SimError::OdeStepNegative { ref compartment, value, t, dt } = e else {
                    unreachable!()
                };
                assert_eq!(compartment, "N");
                assert_eq!(value, -100.0);
                assert_eq!(t, 3.0, "t is the start of the refused step");
                assert_eq!(dt, 200.0);
                assert!(
                    !e.is_structural(),
                    "a negative excursion depends on θ: a fit must reject the θ, not abort"
                );
                let msg = e.to_string();
                assert!(
                    msg.contains("'N'") && msg.contains("dt") && msg.contains("smaller"),
                    "the message must name the compartment and suggest a smaller dt: {msg}"
                );
            }
            other => panic!("the value-only path must refuse N = -100, got {other:?}"),
        }
    }

    /// Float roundoff below zero is not a negative excursion: a result within
    /// `NEG_STATE_CLAMP_EPS` of zero (relative to the compartment's scale) is
    /// set to 0 silently on both paths. `N0 = 100` drained at rate 1 over
    /// `dt = 100 + 1e-8` lands at about `-1e-8`, inside the threshold `-1e-7`.
    #[test]
    fn rk4_step_clamps_roundoff_below_zero_silently() {
        let cm = compiled_constant_drain();
        let mu_idx = cm.model.parameters.iter().position(|p| p.name == "mu").unwrap();
        let mut params = vec![0.0; cm.model.parameters.len()];
        params[mu_idx] = 1.0;
        let nf = cm.model.transitions.len();
        let dt = 100.0 + 1e-8;

        let mut int = vec![100.0];
        let mut real: Vec<f64> = vec![];
        let mut flow = vec![0.0; nf];
        let mut ws = Rk4Workspace::new(&cm, int.len(), real.len(), None);
        let res = rk4_step(&cm, &mut int, &mut real, Some(&mut flow), &params, 0.0, dt, None, None, &[], &mut ws);
        assert!(res.is_ok(), "a roundoff-sized undershoot must clamp silently, got {res:?}");
        assert_eq!(int[0], 0.0);

        let pmi = [mu_idx];
        let mut int2 = vec![100.0];
        let mut flow2 = vec![0.0; nf];
        let mut sens =
            Sens { state: vec![0.0; pmi.len()], flow: vec![0.0; nf * pmi.len()] };
        let res2 = rk4_step(
            &cm, &mut int2, &mut real, Some(&mut flow2), &params, 0.0, dt, None, Some(&mut sens),
            &pmi, &mut ws,
        );
        assert!(res2.is_ok(), "the gradient path tolerates the same roundoff, got {res2:?}");
        assert_eq!(int2[0], 0.0);

        // A compartment that enters the step a few ulps below zero (ten f64
        // drains of 0.1 from 999999937 leave -1.49e-7) and that the step does
        // not move further down has not been overshot by the step: set to 0.
        params[mu_idx] = 0.0;
        let mut int3 = vec![-1.490116e-7];
        let mut flow3 = vec![0.0; nf];
        let res3 =
            rk4_step(&cm, &mut int3, &mut real, Some(&mut flow3), &params, 3.0, 1.0, None, None, &[], &mut ws);
        assert!(res3.is_ok(), "an inherited ulp-sized negative is not the step's doing, got {res3:?}");
        assert_eq!(int3[0], 0.0);
    }

    /// The refusal reaches the whole-run entry point the likelihood paths call
    /// (`run_ode`, under `compute_ode_loglik`) as the same per-θ error, so the
    /// `mh` and dt-check closures (`Err(e) if e.is_structural()` aborts, any
    /// other error scores −∞) reject the θ. The fixture starts `N` at 1000;
    /// drained at rate 300 with `dt = 1` it reaches 100 at `t = 3` and the next
    /// step lands at -200.
    #[test]
    fn run_ode_refuses_a_negative_excursion_as_a_per_theta_error() {
        let cm = compiled_constant_drain();
        let mu_idx = cm.model.parameters.iter().position(|p| p.name == "mu").unwrap();
        let mut params = vec![0.0; cm.model.parameters.len()];
        params[mu_idx] = 300.0;
        let cfg = OdeConfig { t_start: 0.0, t_end: 20.0, dt: 1.0 };
        match run_ode(&cm, &params, &cfg, None, None) {
            Err(e @ SimError::OdeStepNegative { .. }) => {
                assert!(!e.is_structural(), "must reject the θ, not abort the fit: {e}");
                let SimError::OdeStepNegative { ref compartment, value, t, dt } = e else {
                    unreachable!()
                };
                assert_eq!((compartment.as_str(), value, t, dt), ("N", -200.0, 3.0, 1.0));
            }
            other => panic!("expected OdeStepNegative from run_ode, got {other:?}"),
        }
    }

    /// A negative starting count is refused on both ODE paths — the value path
    /// (`run_ode`, under simulate and `compute_ode_loglik`) and the
    /// forward-sensitivity path — with the stochastic backends' error, naming
    /// the compartment and its value. Integrating such a start would run a
    /// negative flow out of `N` in the first step and clamp it to zero.
    /// `N = 2 - k`, a function of the parameters alone, so the cause is
    /// `InitialState` and a fit rejects the θ rather than aborting.
    #[test]
    fn both_ode_paths_refuse_a_negative_starting_count() {
        let mut model = load_golden("pure_death");
        *model.initial_conditions.0.get_mut("N").unwrap() = ir::model::InitSpec::Deterministic(
            Expr::bin_op(ir::expr::BinOp::Sub, Expr::const_(2.0), Expr::param("mu")),
        );
        let cm = CompiledModel::new(model).expect("compiles");
        let mu_idx = cm.model.parameters.iter().position(|p| p.name == "mu").unwrap();
        let mut params = vec![0.0; cm.model.parameters.len()];
        params[mu_idx] = 7.0;
        let cfg = OdeConfig { t_start: 0.0, t_end: 3.0, dt: 1.0 };
        let check = |res: Result<(), SimError>, path: &str| match res {
            Err(e @ SimError::NegativeCount { cause: crate::error::NegativeCountCause::InitialState, .. }) => {
                assert!(!e.is_structural(), "{path}: must reject the θ, not abort the fit: {e}");
                assert!(e.to_string().contains("'N' starts at -5"), "{path}: {e}");
            }
            other => panic!("{path}: expected NegativeCount(InitialState) on N, got {other:?}"),
        };
        check(run_ode(&cm, &params, &cfg, None, None).map(|_| ()), "run_ode");
        check(
            integrate_obs_sensitivity(&cm, &params, &[mu_idx], &[0.0], &cfg, &[1.0, 2.0], cfg.dt).map(|_| ()),
            "integrate_obs_sensitivity",
        );
        // At a θ whose start is non-negative both paths run.
        params[mu_idx] = 0.5;
        assert!(run_ode(&cm, &params, &cfg, None, None).is_ok());
    }

    /// The value path starts from the un-rounded initial state, so the ODE
    /// solution is a smooth function of a parameter that sets an initial count.
    /// `dN/dt = -mu·N` from `N(0) = n0` has cumulative deaths
    /// `n0·(1 − e^{−mu·t})`: the oracle is closed-form, and at `n0 = 2.4` it
    /// differs from the rounded start's (`n0 = 2`) by 20%. The same start is
    /// what the forward-sensitivity path integrates from, so the two paths'
    /// incidence agrees bit for bit at a fractional initial count.
    #[test]
    fn run_ode_starts_from_the_unrounded_initial_state() {
        let mut model = load_golden("pure_death");
        model.parameters.push(ir::parameter::Parameter {
            name: "n0".to_string(),
            ..model.parameters[0].clone()
        });
        *model.initial_conditions.0.get_mut("N").unwrap() =
            ir::model::InitSpec::Deterministic(Expr::param("n0"));
        let cm = CompiledModel::new(model).expect("compiles");
        let idx = |name: &str| cm.model.parameters.iter().position(|p| p.name == name).unwrap();
        let (mu, n0) = (0.1, 2.4);
        let mut params = vec![0.0; cm.model.parameters.len()];
        params[idx("mu")] = mu;
        params[idx("n0")] = n0;
        let cfg = OdeConfig { t_start: 0.0, t_end: cm.model.simulation.t_end, dt: 0.01 };

        let traj = run_ode(&cm, &params, &cfg, None, None).unwrap();
        assert_eq!(traj.snapshots.len(), 21, "one row per unit time on [0, 20]");
        let mut deaths = 0.0;
        for snap in &traj.snapshots[1..] {
            deaths += snap.flows.as_real()[0];
            let oracle = n0 * (1.0 - (-mu * snap.t).exp());
            assert!(
                (deaths - oracle).abs() < 1e-9,
                "t = {}: cumulative deaths {deaths} vs n0·(1 − e^(−mu·t)) = {oracle}; a start \
                 rounded to 2 would give {}",
                snap.t,
                2.0 * (1.0 - (-mu * snap.t).exp()),
            );
        }

        let obs_times = [1.0, 2.0, 3.0];
        let recs = integrate_obs_sensitivity(&cm, &params, &[], &[], &cfg, &obs_times, cfg.dt).unwrap();
        for (rec, snap) in recs.iter().zip(&traj.snapshots[1..]) {
            assert_eq!(rec.t, snap.t);
            assert_eq!(
                rec.inc[0].to_bits(),
                snap.flows.as_real()[0].to_bits(),
                "t = {}: the value path's incidence is not the gradient path's",
                snap.t,
            );
        }
    }

    fn load_golden(name: &str) -> ir::Model {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let path = std::path::PathBuf::from(&manifest)
            .join("../../../ir/golden")
            .join(format!("{name}.ir.json"));
        let contents =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
        ir::from_str(&contents).unwrap_or_else(|e| panic!("parse {name}: {e}"))
    }

    /// Coarse-burn-in gate: a model with a `balance {}` block is refused
    /// under coarse burn-in: balance is applied every substep, so coarsening the
    /// warm-up would change how often it fires (a semantic change, not a bounded
    /// discretization error). `seir_pop_balance` (ocaml/golden) is the only
    /// balance golden; load it directly (it lives outside `ir/golden`). The refusal
    /// is specific to coarse burn-in: without it the same model is not gated (control).
    #[test]
    fn run_ode_coarse_burnin_refuses_balance_model() {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let path = std::path::PathBuf::from(&manifest)
            .join("../../../ocaml/golden/seir_pop_balance.ir.json");
        let mut model = ir::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        // Fixture params are `required` (no defaults); inject values so it compiles.
        for p in &mut model.parameters {
            if p.value.resolved_value().is_none() {
                let v = match p.name.as_str() {
                    "beta" => 0.3, "sigma" => 0.2, "gamma" => 0.1, "pop_mean" => 10000.0,
                    "pop_amp" => 0.1, "I0" => 10.0, "immune0" => 100.0, _ => 0.5,
                };
                p.value = p.value.with_value(v);
            }
        }
        let compiled = CompiledModel::new(model).unwrap();
        assert!(compiled.model.balance.is_some(), "fixture must have a balance block");

        let mut params = vec![0.0; compiled.param_index.len()];
        for p in &compiled.model.parameters {
            params[compiled.param_index[p.name.as_str()]] = p.value.resolved_value().unwrap();
        }
        let cfg = OdeConfig { t_start: 0.0, t_end: 200.0, dt: 1.0 };

        // Coarse active (burnin_dt 5 > dt 1, cond_from 100 > t_start 0) ⇒ refused.
        let coarse = Some(CoarseBurnin { burnin_dt: 5.0, cond_from: 100.0 });
        match run_ode(&compiled, &params, &cfg, None, coarse) {
            Err(SimError::Validation(m)) => assert!(
                m.contains("balance") && m.contains("burnin_dt"),
                "the gate must name balance + burnin_dt, got: {m}"
            ),
            other => panic!("expected a balance/burnin_dt Validation error, got {other:?}"),
        }

        // Control: the refusal is specific to coarse burn-in. Without it the
        // balance gate must not fire (any other outcome, Ok or an unrelated
        // error, is fine).
        if let Err(SimError::Validation(m)) = run_ode(&compiled, &params, &cfg, None, None) {
            assert!(
                !(m.contains("balance") && m.contains("burnin_dt")),
                "the balance/burnin_dt refusal must not fire without coarse: {m}"
            );
        }
    }

    /// Integrate the compartments `x` and cumulative flow (and, when `with_sens`,
    /// the forward sensitivities [`Sens`]: `state[comp*d+param]=∂x/∂θ` and
    /// `flow[tr*d+param]=∂(cumulative flow)/∂θ`) from `t=0` to `t_end` with fixed
    /// step `dt`. `params` is passed by value at eval (read by index, no folding),
    /// so the value path can be re-evaluated at a perturbed θ for the
    /// finite-difference oracle without recompiling. `S(0)=0` and `acc_sens(0)=0`
    /// (initial counts/flows are constants, not functions of θ). Returns
    /// `(x(t_end), cumulative flow(t_end), Sens(t_end)?)`.
    fn integrate(
        cm: &CompiledModel,
        params: &[f64],
        init: &[f64],
        param_model_idx: &[usize],
        t_end: f64,
        dt: f64,
        with_sens: bool,
    ) -> (Vec<f64>, Vec<f64>, Option<Sens>) {
        let ni = init.len();
        let nf = cm.model.transitions.len();
        let d = param_model_idx.len();
        let mut int = init.to_vec();
        let mut real: Vec<f64> = vec![];
        let mut flow = vec![0.0f64; nf];
        let mut sens = Sens { state: vec![0.0f64; ni * d], flow: vec![0.0f64; nf * d] };

        let n_steps = (t_end / dt).round() as usize;
        let mut t = 0.0;
        let mut ws = Rk4Workspace::new(cm, ni, real.len(), None);
        for _ in 0..n_steps {
            if with_sens {
                rk4_step(
                    cm, &mut int, &mut real, Some(&mut flow), params, t, dt, None,
                    Some(&mut sens), param_model_idx, &mut ws,
                )
                .expect("rk4_step");
            } else {
                rk4_step(cm, &mut int, &mut real, Some(&mut flow), params, t, dt, None, None, &[], &mut ws)
                    .expect("rk4_step");
            }
            t += dt;
        }
        (int, flow, if with_sens { Some(sens) } else { None })
    }

    /// The forward sensitivity, checked end to end against both a
    /// finite difference of the integrated trajectory and the closed form
    /// `∂N/∂mu = -t·N(t)`. It checks the Rust sensitivity assembly
    /// (`sensitivity_derivs` + the augmented `(x, S)` RK4 stages): it integrates
    /// `x(t)` and `S(t) = ∂x/∂mu` together, then checks `S(t_end)` against a
    /// central finite difference of `x(t_end)` under a `mu`-perturbation, which
    /// covers the derivative assembly and the integration coupling, not just
    /// one rate evaluation.
    #[test]
    fn forward_sensitivity_matches_finite_difference_and_analytic() {
        let cm = compiled_pure_death();
        let mu = 0.1;
        let n0 = 1000.0; // pure_death initial_conditions: {"N": {"deterministic": {"const": 1000}}}
        let t_end = 5.0;
        let dt = 0.01;
        let pmi = [0usize]; // mu is model param index 0 (the only parameter)

        // Integrate x and S together.
        let (int, _flow, sens) = integrate(&cm, &[mu], &[n0], &pmi, t_end, dt, true);
        let n_final = int[0];
        let s_final = sens.unwrap().state[0];

        // Central finite difference of the same discrete integrator: S(t_end) is
        // the exact derivative of the discrete N(t_end), so this matches to FD
        // truncation (O(eps²)), far tighter than the analytic comparison.
        let eps = 1e-5;
        let (int_p, _, _) = integrate(&cm, &[mu + eps], &[n0], &pmi, t_end, dt, false);
        let (int_m, _, _) = integrate(&cm, &[mu - eps], &[n0], &pmi, t_end, dt, false);
        let s_fd = (int_p[0] - int_m[0]) / (2.0 * eps);

        // Closed form: N(t) = N0·e^{-mu·t}, ∂N/∂mu = -t·N(t). Compared at a looser
        // tolerance because it carries the RK4 discretization error the FD does not.
        let n_analytic = n0 * (-mu * t_end).exp();
        let s_analytic = -t_end * n_analytic;

        // Sanity: the value path itself tracks the exponential (RK4, dt=0.01).
        assert!(
            (n_final - n_analytic).abs() < 1e-3 * n_analytic,
            "N(t_end) {n_final} vs analytic {n_analytic}"
        );

        // S vs finite difference — the assembly + integration are self-consistent.
        assert!(
            (s_final - s_fd).abs() < 1e-4 * s_fd.abs(),
            "S(t_end) {s_final} vs finite difference {s_fd} (rel err {})",
            ((s_final - s_fd) / s_fd).abs()
        );

        // S vs analytic: the assembly integrates the right sensitivity, not just
        // a self-consistent wrong one.
        assert!(
            (s_final - s_analytic).abs() < 1e-3 * s_analytic.abs(),
            "S(t_end) {s_final} vs analytic {s_analytic} (rel err {})",
            ((s_final - s_analytic) / s_analytic).abs()
        );
    }

    /// The flow-sensitivity (`acc_sens = ∂(cumulative flow)/∂θ`) validated against
    /// both a finite difference of the integrated cumulative flow and the closed
    /// form. For pure_death the single transition's cumulative flow is
    /// `∫ mu·N dt = N0(1−e^{−mu·t}) = N0 − N(t)`, so `∂flow/∂mu = N0·t·e^{−mu·t} =
    /// −∂N/∂mu` — the flow sensitivity is the negative of the state sensitivity,
    /// an independent check on the raw (no-stoich) `d_flow` accumulator.
    #[test]
    fn flow_sensitivity_matches_finite_difference_and_analytic() {
        let cm = compiled_pure_death();
        let mu = 0.1;
        let n0 = 1000.0;
        let t_end = 5.0;
        let dt = 0.01;
        let pmi = [0usize];

        let (_, flow, sens) = integrate(&cm, &[mu], &[n0], &pmi, t_end, dt, true);
        let flow_final = flow[0];
        let flow_sens = sens.unwrap().flow[0];

        // Central FD of the cumulative flow.
        let eps = 1e-5;
        let (_, fp, _) = integrate(&cm, &[mu + eps], &[n0], &pmi, t_end, dt, false);
        let (_, fm, _) = integrate(&cm, &[mu - eps], &[n0], &pmi, t_end, dt, false);
        let flow_fd = (fp[0] - fm[0]) / (2.0 * eps);

        let flow_analytic = n0 * (1.0 - (-mu * t_end).exp());
        let flow_sens_analytic = n0 * t_end * (-mu * t_end).exp();

        assert!(
            (flow_final - flow_analytic).abs() < 1e-3 * flow_analytic,
            "cumulative flow {flow_final} vs analytic {flow_analytic}"
        );
        assert!(
            (flow_sens - flow_fd).abs() < 1e-4 * flow_fd.abs(),
            "∂flow/∂mu {flow_sens} vs finite difference {flow_fd}"
        );
        assert!(
            (flow_sens - flow_sens_analytic).abs() < 1e-3 * flow_sens_analytic,
            "∂flow/∂mu {flow_sens} vs analytic {flow_sens_analytic}"
        );
    }

    /// The `d>1` / off-diagonal gate: on `two_state` (A⇌B, params alpha & beta_r)
    /// the full `2×2` sensitivity `S[comp, param]` is integrated and checked
    /// column-by-column against a central finite difference in each parameter
    /// independently. This exercises the row-major `s[comp*d + param]` indexing and
    /// the cross-compartment coupling (`∂B/∂alpha ≠ 0` though alpha enters only the
    /// A-rate) — a transposition bug that `pure_death` (`d=ni=1`) cannot see.
    #[test]
    fn forward_sensitivity_two_state_offdiagonal_matches_fd() {
        let cm = compiled_two_state();
        let base = [0.5f64, 0.3]; // alpha, beta_r  (model param indices 0, 1)
        let init = [80.0f64, 20.0]; // A, B          (compartment indices 0, 1)
        let pmi = [0usize, 1];
        let d = 2;
        let t_end = 4.0;
        let dt = 0.01;

        let (_, _, sens) = integrate(&cm, &base, &init, &pmi, t_end, dt, true);
        let sens = sens.unwrap();
        let s = &sens.state; // [∂A/∂α, ∂A/∂β, ∂B/∂α, ∂B/∂β]
        let fs = &sens.flow; // [∂flow_fwd/∂α, ∂flow_fwd/∂β, ∂flow_bwd/∂α, ∂flow_bwd/∂β]

        // Central FD in each parameter independently, for both the state and the
        // cumulative-flow trajectories (nf=2 transitions, d=2 params).
        let eps = 1e-5;
        let mut fd_state = [0.0f64; 4];
        let mut fd_flow = [0.0f64; 4];
        for (pk, _) in pmi.iter().enumerate() {
            let mut pp = base;
            let mut pm = base;
            pp[pk] += eps;
            pm[pk] -= eps;
            let (xp, flp, _) = integrate(&cm, &pp, &init, &pmi, t_end, dt, false);
            let (xm, flm, _) = integrate(&cm, &pm, &init, &pmi, t_end, dt, false);
            for comp in 0..init.len() {
                // FD[comp][pk] lands at the same row-major slot the assembly fills.
                fd_state[comp * d + pk] = (xp[comp] - xm[comp]) / (2.0 * eps);
            }
            for tr in 0..2 {
                fd_flow[tr * d + pk] = (flp[tr] - flm[tr]) / (2.0 * eps);
            }
        }

        for k in 0..4 {
            assert!(
                (s[k] - fd_state[k]).abs() < 1e-4 * fd_state[k].abs().max(1.0),
                "S[{k}] = {} vs finite difference {} (comp {}, param {})",
                s[k],
                fd_state[k],
                k / d,
                k % d
            );
            assert!(
                (fs[k] - fd_flow[k]).abs() < 1e-4 * fd_flow[k].abs().max(1.0),
                "flow_sens[{k}] = {} vs finite difference {} (transition {}, param {})",
                fs[k],
                fd_flow[k],
                k / d,
                k % d
            );
        }
        // Guard that the off-diagonals are genuinely non-trivial (else the test
        // would pass on an all-zero S): ∂B/∂α (slot 2) must be materially nonzero,
        // and likewise the forward flow must depend on beta_r (slot 1) through the
        // backward-transition coupling.
        assert!(
            s[2].abs() > 1.0,
            "off-diagonal ∂B/∂alpha should be materially nonzero, got {}",
            s[2]
        );
        assert!(
            fs[1].abs() > 1.0,
            "off-diagonal ∂flow_fwd/∂beta_r should be materially nonzero, got {}",
            fs[1]
        );
    }

    /// The schedule-driven recorder (`integrate_obs_sensitivity`), the det_grad
    /// integration half, checked over ≥2 obs reset intervals (the gh#187
    /// silent-gap gate: a prevalence-only or single-interval check passes with the
    /// incidence-reset bugged). On two_state (A⇌B) with obs at t=10,20,30:
    ///
    /// - `state_sens` and per-interval `inc_sens` are checked against central
    ///   finite differences of the recorder's own `counts`/`inc` — validating the
    ///   schedule-driven sensitivity carry + the `arrive` reuse.
    /// - a mass-balance identity `A(30) = A0 − Σinc_fwd + Σinc_bwd` checks the
    ///   incidence reset independently: a broken reset makes both `inc` and
    ///   `inc_sens` consistently wrong (so FD alone can't see it), but over-counts
    ///   the summed incidence and fails the balance.
    #[test]
    fn obs_sensitivity_recorder_matches_fd_over_reset_intervals() {
        let cm = compiled_two_state();
        let base = [0.5f64, 0.3];
        let pmi = [0usize, 1];
        let d = 2;
        let ni = 2; // A, B
        let n_tr = 2; // forward, backward
        let cfg = OdeConfig { t_start: 0.0, t_end: 30.0, dt: 0.25 };
        let obs = [10.0f64, 20.0, 30.0];
        let seed = vec![0.0f64; ni * d]; // params don't enter two_state's initial counts

        let recs = integrate_obs_sensitivity(&cm, &base, &pmi, &seed, &cfg, &obs, cfg.dt).unwrap();
        assert_eq!(recs.len(), 3, "one record per obs time");

        // Central FD in each parameter (hoisted: perturbation depends on the param,
        // not the record).
        let eps = 1e-5;
        let perturbed: Vec<(Vec<ObsSensitivity>, Vec<ObsSensitivity>)> = (0..d)
            .map(|pk| {
                let mut pp = base;
                let mut pm = base;
                pp[pk] += eps;
                pm[pk] -= eps;
                (
                    integrate_obs_sensitivity(&cm, &pp, &pmi, &seed, &cfg, &obs, cfg.dt).unwrap(),
                    integrate_obs_sensitivity(&cm, &pm, &pmi, &seed, &cfg, &obs, cfg.dt).unwrap(),
                )
            })
            .collect();

        for (ri, rec) in recs.iter().enumerate() {
            // The record is tagged with its obs time, and two_state has no
            // real-valued compartments (the recorder still carries the block).
            assert!((rec.t - obs[ri]).abs() < 1e-9, "record {ri} tagged t={}", rec.t);
            assert!(rec.real.is_empty(), "two_state has no real compartments");
            for pk in 0..d {
                let (rp, rm) = &perturbed[pk];
                for comp in 0..ni {
                    let fd = (rp[ri].counts[comp] - rm[ri].counts[comp]) / (2.0 * eps);
                    let sym = rec.state_sens[comp * d + pk];
                    assert!(
                        (sym - fd).abs() < 1e-4 * fd.abs().max(1.0),
                        "state_sens rec{ri} comp{comp} p{pk}: {sym} vs FD {fd}"
                    );
                }
                for tr in 0..n_tr {
                    let fd = (rp[ri].inc[tr] - rm[ri].inc[tr]) / (2.0 * eps);
                    let sym = rec.inc_sens[tr * d + pk];
                    assert!(
                        (sym - fd).abs() < 1e-4 * fd.abs().max(1.0),
                        "inc_sens rec{ri} tr{tr} p{pk}: {sym} vs FD {fd}"
                    );
                }
            }
        }

        // Independent reset check: mass balance over the whole [0,30] window.
        // forward removes A, backward adds A; the per-interval incidences must sum
        // to the total flow, so A(30) = A0 − Σinc_fwd + Σinc_bwd.
        let sum_fwd: f64 = recs.iter().map(|r| r.inc[0]).sum();
        let sum_bwd: f64 = recs.iter().map(|r| r.inc[1]).sum();
        let a_final = recs.last().unwrap().counts[0];
        let a0 = 80.0;
        assert!(
            (a_final - (a0 - sum_fwd + sum_bwd)).abs() < 1e-6,
            "mass balance A(30)={a_final} vs A0−Σfwd+Σbwd={}",
            a0 - sum_fwd + sum_bwd
        );
        // The reset is genuinely exercised: per-interval forward incidence must
        // decrease across intervals (A relaxes toward equilibrium), which a
        // never-reset cumulative accumulator would violate (it would increase).
        assert!(
            recs[2].inc[0] < recs[0].inc[0],
            "per-interval forward incidence should decrease (reset working): \
             {} !< {}",
            recs[2].inc[0],
            recs[0].inc[0]
        );
    }

    /// The value path (`S = None`) is byte-identical to the state of a
    /// sensitivity run: integrating with `with_sens=false` reproduces the same `N(t_end)`
    /// the sensitivity run produces for `x`, so carrying `S` never perturbs the
    /// compartment trajectory (the augmented system is triangular — `dx/dt` does
    /// not depend on `S`).
    #[test]
    fn value_path_unchanged_by_sensitivity_carry() {
        let cm = compiled_pure_death();
        let (with, _, _) = integrate(&cm, &[0.1], &[1000.0], &[0], 5.0, 0.01, true);
        let (without, _, _) = integrate(&cm, &[0.1], &[1000.0], &[0], 5.0, 0.01, false);
        assert_eq!(
            with[0].to_bits(),
            without[0].to_bits(),
            "carrying S must not change the compartment trajectory bit-for-bit"
        );
    }

    /// gh#692: every ODE integration path refuses a negative propensity with the
    /// same typed error chain-binomial and Gillespie raise
    /// (`SimError::NegativePropensity`), instead of integrating it as a negative
    /// flow. `pure_death`'s rate is `mu·N`; at `mu = -0.1` it is negative from the
    /// first stage (`N0 > 0`). Exercised at the stepper level (the value-only
    /// RK4 step, the forward-sensitivity RK4 step of the gradient path) and on the
    /// whole-run drivers (fixed RK4, coarse burn-in RK4, adaptive DOPRI5 `rk45`), so
    /// no driver reaches a trajectory around the guard.
    #[test]
    fn every_ode_path_refuses_a_negative_propensity() {
        fn assert_negative_propensity(res: Result<(), SimError>, path: &str) {
            match res {
                Err(SimError::NegativePropensity { transition, value, .. }) => {
                    assert_eq!(transition, "death", "{path}: names the transition");
                    assert!(value < 0.0, "{path}: carries the negative value, got {value}");
                }
                other => panic!("{path}: expected NegativePropensity, got {other:?}"),
            }
        }
        let cm = compiled_pure_death();
        let params = [-0.1];
        let nf = cm.model.transitions.len();

        // Value-only RK4 step (forward simulate, mh / nlopt likelihood).
        let (mut int, mut real, mut flow) = (vec![1000.0], Vec::<f64>::new(), vec![0.0; nf]);
        let mut ws = Rk4Workspace::new(&cm, int.len(), real.len(), None);
        let res =
            rk4_step(&cm, &mut int, &mut real, Some(&mut flow), &params, 0.0, 0.1, None, None, &[], &mut ws);
        assert_negative_propensity(res, "rk4 value step");

        // Forward-sensitivity RK4 step (the ODE gradient path).
        let pmi = [0usize];
        let (mut int, mut real, mut flow) = (vec![1000.0], Vec::<f64>::new(), vec![0.0; nf]);
        let mut sens = Sens { state: vec![0.0; 1], flow: vec![0.0; nf] };
        let res = rk4_step(
            &cm, &mut int, &mut real, Some(&mut flow), &params, 0.0, 0.1, None,
            Some(&mut sens), &pmi, &mut ws,
        );
        assert_negative_propensity(res, "rk4 sensitivity step");

        // Whole-run drivers: fixed RK4, coarse burn-in RK4, adaptive DOPRI5.
        let cfg = OdeConfig { t_start: 0.0, t_end: 20.0, dt: 0.1 };
        assert_negative_propensity(
            run_ode(&cm, &params, &cfg, None, None).map(|_| ()),
            "run_ode rk4",
        );
        let coarse = Some(CoarseBurnin { burnin_dt: 1.0, cond_from: 10.0 });
        assert_negative_propensity(
            run_ode(&cm, &params, &cfg, None, coarse).map(|_| ()),
            "run_ode rk4 coarse burn-in",
        );
        let mut rk45 = (*cm.model).clone();
        rk45.simulation.integrator = ir::model::Integrator::Rk45 { atol: None, rtol: None };
        let rk45 = CompiledModel::new(rk45).unwrap();
        assert_negative_propensity(
            run_ode(&rk45, &params, &cfg, None, None).map(|_| ()),
            "run_ode rk45",
        );
    }

    /// gh#692 support boundary. The guard applies to rates evaluated at a state
    /// inside support (no negative compartment), not to an RK stage that
    /// overshoots below zero.
    ///
    /// Overshoot, accepted: `pure_death` (`dN/dt = −μN`) at μ·dt = 2. RK4's
    /// stage-4 state is `N·(1 + z + z²/2 + z³/4)` with `z = −2`, i.e. `−N`, so
    /// the rate `μ·N` is negative at that stage — yet the accepted step is
    /// `N·R(−2) = N/3 > 0`. The step must be taken, not refused.
    ///
    /// Negative at a valid state, refused: rate `(beta − c)·N` with `c > beta`,
    /// negative at the (non-negative) initial state.
    #[test]
    fn ode_guard_holds_at_valid_states_not_at_overshooting_stages() {
        let cm = compiled_pure_death();
        let nf = cm.model.transitions.len();

        // μ·dt = 2: one RK4 step from N = 1000 lands on 1000/3.
        let (mut int, mut real, mut flow) = (vec![1000.0], Vec::<f64>::new(), vec![0.0; nf]);
        let mut ws = Rk4Workspace::new(&cm, int.len(), real.len(), None);
        rk4_step(&cm, &mut int, &mut real, Some(&mut flow), &[2.0], 0.0, 1.0, None, None, &[], &mut ws)
            .expect("an overshooting RK4 stage is not a model-support violation");
        assert!(
            (int[0] - 1000.0 / 3.0).abs() < 1e-9,
            "RK4 step at μ·dt = 2 is N·R(−2) = N/3, got {}",
            int[0]
        );
        // Whole-run: the same regime over many steps completes.
        let cfg = OdeConfig { t_start: 0.0, t_end: 20.0, dt: 1.0 };
        run_ode(&cm, &[2.0], &cfg, None, None)
            .expect("μ·dt = 2 integrates without error on fixed RK4");

        // (beta − c)·N with beta = 0.1, c = 0.5: negative at the initial state.
        let mut model = load_golden("pure_death");
        model.transitions[0].rate = Expr::bin_op(
            ir::expr::BinOp::Mul,
            Expr::bin_op(ir::expr::BinOp::Sub, Expr::param("mu"), Expr::const_(0.5)),
            Expr::pop("N"),
        );
        let cm = CompiledModel::new(model).unwrap();
        match run_ode(&cm, &[0.1], &OdeConfig { t_start: 0.0, t_end: 20.0, dt: 0.1 }, None, None) {
            Err(SimError::NegativePropensity { transition, value, .. }) => {
                assert_eq!(transition, "death");
                assert!(value < 0.0, "carries the negative rate, got {value}");
            }
            other => panic!("(beta − c)·N < 0 at a valid state must refuse, got {other:?}"),
        }
    }

    /// Regression test for cross-rate CSE, run-length compressed `OdePlan`
    /// (`MoveRun` / `DrainRun` / `BirthSelfRun`), and `flow_subset` tracking
    /// on a stratified multi-cohort model with shared FOI and time-varying
    /// forcings. Verifies:
    /// 1. `FlatVm` hoists shared FOI / forcing subexpressions into CSE slots
    ///    and `OdePlan` coalesces stride-1 cohort runs.
    /// 2. Full ODE trajectories (states + flows) are bit-for-bit identical
    ///    between the fast path and `no_binding_cache` fallback.
    /// 3. `run_ode_with_sink` with a `flow_subset` matches full-flow `run_ode`
    ///    bit-for-bit on both RK4 and DOPRI5 (`rk45`).
    /// 4. Negative linear factors fall back to exact declaration-order guards.
    #[test]
    fn stratified_cohort_ode_plan_and_flow_subset_are_bit_identical() {
        use ir::expr::{BinOp, Expr, TimeFuncRef, TimeFuncWrap, UnOp};
        use ir::model::{
            Compartment, CompartmentKind, InitialConditions, Integrator, OutputSchedule,
            RegularOutputSchedule,
        };
        use ir::time_func::{InterpMethod, Interpolated, TimeFuncKind, TimeFunction};
        use ir::transition::{DrawMethod, StoichiometryEntry, Transition};

        let k = 8usize;
        let mut compartments = Vec::with_capacity(4 * k);
        let mut init_entries = Vec::with_capacity(4 * k);
        for prefix in ["S", "E", "I", "R"] {
            for c in 0..k {
                let name = format!("{prefix}_{c}");
                compartments.push(Compartment {
                    name: name.clone(),
                    kind: CompartmentKind::Integer,
                });
                let v = match prefix {
                    "S" => 1000.0 + (c as f64) * 50.0,
                    "E" => 5.0 + (c as f64),
                    "I" => 10.0 + (c as f64) * 2.0,
                    _ => 200.0 + (c as f64) * 10.0,
                };
                init_entries.push((name, v));
            }
        }

        let tf_expr = |name: &str| {
            Expr::TimeFunc(TimeFuncWrap {
                time_func: TimeFuncRef { name: name.to_string() },
            })
        };

        // Shared FOI = beta * (1 + amp * sin(2*pi*t/365)) * (sum_c I_c / sum_c N_c) * school(t)
        let sum_i = Expr::pop_sum((0..k).map(|c| format!("I_{c}")).collect());
        let sum_n = Expr::pop_sum(
            ["S", "E", "I", "R"]
                .into_iter()
                .flat_map(|p| (0..k).map(move |c| format!("{p}_{c}")))
                .collect(),
        );
        let seas = Expr::bin_op(
            BinOp::Add,
            Expr::const_(1.0),
            Expr::bin_op(
                BinOp::Mul,
                Expr::param("amp"),
                Expr::un_op(
                    UnOp::Sin,
                    Expr::bin_op(
                        BinOp::Div,
                        Expr::bin_op(BinOp::Mul, Expr::const_(std::f64::consts::TAU), Expr::time()),
                        Expr::const_(365.0),
                    ),
                ),
            ),
        );
        let foi = Expr::bin_op(
            BinOp::Mul,
            Expr::bin_op(
                BinOp::Mul,
                Expr::bin_op(BinOp::Mul, Expr::param("beta"), seas),
                tf_expr("school"),
            ),
            Expr::bin_op(BinOp::Div, sum_i, sum_n),
        );
        let mig_in = Expr::bin_op(BinOp::Max, Expr::const_(0.0), tf_expr("mig"));
        let mig_out = Expr::bin_op(
            BinOp::Max,
            Expr::const_(0.0),
            Expr::bin_op(BinOp::Sub, Expr::const_(0.0), tf_expr("mig")),
        );

        let mk_tr = |name: String, stoich: Vec<StoichiometryEntry>, rate: Expr| Transition {
            name,
            stoichiometry: stoich,
            rate,
            metadata: None,
            draw_method: DrawMethod::Poisson,
            rate_grad: Default::default(),
            rate_state_grad: Default::default(),
            lineage: None,
        };

        let mut transitions = Vec::new();
        // MoveRun 1: S_c -> E_c at foi * S_c
        for c in 0..k {
            transitions.push(mk_tr(
                format!("inf_{c}"),
                vec![StoichiometryEntry(format!("S_{c}"), -1), StoichiometryEntry(format!("E_{c}"), 1)],
                Expr::bin_op(BinOp::Mul, foi.clone(), Expr::pop(format!("S_{c}"))),
            ));
        }
        // MoveRun 2: E_c -> I_c at sigma * E_c
        for c in 0..k {
            transitions.push(mk_tr(
                format!("prog_{c}"),
                vec![StoichiometryEntry(format!("E_{c}"), -1), StoichiometryEntry(format!("I_{c}"), 1)],
                Expr::bin_op(BinOp::Mul, Expr::param("sigma"), Expr::pop(format!("E_{c}"))),
            ));
        }
        // MoveRun 3 (observed subset): I_c -> R_c at gamma * I_c
        let rec_start = transitions.len();
        for c in 0..k {
            transitions.push(mk_tr(
                format!("rec_{c}"),
                vec![StoichiometryEntry(format!("I_{c}"), -1), StoichiometryEntry(format!("R_{c}"), 1)],
                Expr::bin_op(BinOp::Mul, Expr::param("gamma"), Expr::pop(format!("I_{c}"))),
            ));
        }
        // DrainRun: S_c -> ∅ at (mu + mig_out) * S_c
        let drain_factor = Expr::bin_op(BinOp::Add, Expr::param("mu"), mig_out);
        for c in 0..k {
            transitions.push(mk_tr(
                format!("drain_S_{c}"),
                vec![StoichiometryEntry(format!("S_{c}"), -1)],
                Expr::bin_op(BinOp::Mul, drain_factor.clone(), Expr::pop(format!("S_{c}"))),
            ));
        }
        // BirthSelfRun: ∅ -> S_c at mig_in * S_c
        for c in 0..k {
            transitions.push(mk_tr(
                format!("imm_S_{c}"),
                vec![StoichiometryEntry(format!("S_{c}"), 1)],
                Expr::bin_op(BinOp::Mul, mig_in.clone(), Expr::pop(format!("S_{c}"))),
            ));
        }

        let mut model = load_golden("pure_death");
        let base_param = model.parameters[0].clone();
        let mk_param = |name: &str, v: f64| ir::parameter::Parameter {
            name: name.to_string(),
            value: base_param.value.clone().with_value(v),
            ..base_param.clone()
        };
        model.name = "test_stratified_cohort".to_string();
        model.compartments = compartments;
        model.parameters = vec![
            mk_param("beta", 0.4),
            mk_param("amp", 0.2),
            mk_param("sigma", 0.125),
            mk_param("gamma", 0.2),
            mk_param("mu", 1e-4),
        ];
        model.transitions = transitions;
        model.initial_conditions = InitialConditions::constants(init_entries);
        model.time_functions = vec![
            TimeFunction {
                name: "school".to_string(),
                kind: TimeFuncKind::Interpolated(Interpolated::knots(
                    vec![Expr::const_(0.0), Expr::const_(10.0), Expr::const_(20.0), Expr::const_(30.0)],
                    vec![Expr::const_(1.0), Expr::const_(0.5), Expr::const_(1.2), Expr::const_(0.8)],
                    InterpMethod::Constant,
                )),
                dim: (0, 0),
                lag: None,
                data_source: None,
            },
            TimeFunction {
                name: "mig".to_string(),
                kind: TimeFuncKind::Interpolated(Interpolated::knots(
                    vec![Expr::const_(0.0), Expr::const_(15.0), Expr::const_(30.0)],
                    vec![Expr::const_(0.002), Expr::const_(-0.003), Expr::const_(0.004)],
                    InterpMethod::Linear,
                )),
                dim: (0, -1),
                lag: None,
                data_source: None,
            },
        ];
        model.simulation.t_start = 0.0;
        model.simulation.t_end = 30.0;
        model.simulation.dt = Some(0.25);
        model.simulation.integrator = Integrator::Rk4;
        model.output.times = OutputSchedule::Regular(RegularOutputSchedule { start: 0.0, step: 5.0 });

        let cm_fast = CompiledModel::new(model.clone()).unwrap();
        let mut cm_nocache = CompiledModel::new(model.clone()).unwrap();
        cm_nocache.eval.no_binding_cache = true;

        // 1. Structural checks: CSE hoisted shared expressions and OdePlan coalesced runs.
        assert!(
            !cm_fast.resolved.flat_vm.cse_progs.is_empty(),
            "expected cross-rate CSE slots for shared FOI and migration expressions"
        );
        let plan = OdePlan::build(&cm_fast, None);
        assert!(
            plan.ops.len() <= 5,
            "expected 5 coalesced runs for 5*K={} transitions, got {} ops: {:?}",
            5 * k,
            plan.ops.len(),
            plan.ops
        );
        assert!(plan.ops.iter().any(|op| matches!(op, OdeOp::MoveRun { len, .. } if *len == k as u32)));
        assert!(plan.ops.iter().any(|op| matches!(op, OdeOp::DrainRun { len, .. } if *len == k as u32)));
        assert!(plan.ops.iter().any(|op| matches!(op, OdeOp::BirthSelfRun { len, .. } if *len == k as u32)));

        let params = [0.4, 0.2, 0.125, 0.2, 1e-4];
        let cfg = OdeConfig { t_start: 0.0, t_end: 30.0, dt: 0.25 };

        // 2. Bit-identity vs no_binding_cache fallback.
        let traj_fast = run_ode(&cm_fast, &params, &cfg, None, None).unwrap();
        let traj_ref = run_ode(&cm_nocache, &params, &cfg, None, None).unwrap();
        assert_eq!(traj_fast.snapshots.len(), traj_ref.snapshots.len());
        for (sf, sr) in traj_fast.snapshots.iter().zip(&traj_ref.snapshots) {
            assert_eq!(sf.t.to_bits(), sr.t.to_bits());
            assert_eq!(sf.int_state.counts, sr.int_state.counts);
            let ff = sf.flows.as_real();
            let fr = sr.flows.as_real();
            assert_eq!(ff.len(), fr.len());
            for (a, b) in ff.iter().zip(fr.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "flow mismatch at t={}: {a} vs {b}", sf.t);
            }
        }

        // 3. flow_subset bit-identity on both RK4 and DOPRI5 (rk45).
        let subset: Vec<usize> = (rec_start..rec_start + k).collect();
        let mut sub_rows: Vec<(f64, Vec<i64>, Vec<f64>)> = Vec::new();
        run_ode_with_sink(&cm_fast, &params, &cfg, None, None, Some(&subset), |t, int, _real, fl| {
            let counts = int.iter().map(|&x| x.max(0.0).round() as i64).collect();
            sub_rows.push((t, counts, fl.to_vec()));
            ControlFlow::Continue(())
        })
        .unwrap();
        assert_eq!(sub_rows.len(), traj_fast.snapshots.len());
        for ((t, counts, fl), snap) in sub_rows.iter().zip(&traj_fast.snapshots) {
            assert_eq!(t.to_bits(), snap.t.to_bits());
            assert_eq!(counts, &snap.int_state.counts);
            assert_eq!(fl.len(), subset.len());
            let full_fl = snap.flows.as_real();
            for (slot, &tr_idx) in subset.iter().enumerate() {
                assert_eq!(
                    fl[slot].to_bits(),
                    full_fl[tr_idx].to_bits(),
                    "RK4 subset flow mismatch at t={t} tr={tr_idx}"
                );
            }
        }

        // DOPRI5 (rk45) with flow_subset vs full flows.
        let mut rk45_model = model;
        rk45_model.simulation.integrator = Integrator::Rk45 { atol: Some(1e-8), rtol: Some(1e-6) };
        let cm_rk45 = CompiledModel::new(rk45_model).unwrap();
        let traj_rk45 = run_ode(&cm_rk45, &params, &cfg, None, None).unwrap();
        let mut rk45_sub: Vec<(f64, Vec<i64>, Vec<f64>)> = Vec::new();
        run_ode_with_sink(&cm_rk45, &params, &cfg, None, None, Some(&subset), |t, int, _real, fl| {
            let counts = int.iter().map(|&x| x.max(0.0).round() as i64).collect();
            rk45_sub.push((t, counts, fl.to_vec()));
            ControlFlow::Continue(())
        })
        .unwrap();
        assert_eq!(rk45_sub.len(), traj_rk45.snapshots.len());
        for ((t, counts, fl), snap) in rk45_sub.iter().zip(&traj_rk45.snapshots) {
            assert_eq!(t.to_bits(), snap.t.to_bits());
            assert_eq!(counts, &snap.int_state.counts);
            let full_fl = snap.flows.as_real();
            for (slot, &tr_idx) in subset.iter().enumerate() {
                assert_eq!(
                    fl[slot].to_bits(),
                    full_fl[tr_idx].to_bits(),
                    "RK45 subset flow mismatch at t={t} tr={tr_idx}"
                );
            }
        }

        // 4. Cold guarded fallback on negative factor reports exact first offending transition.
        let bad_params = [0.4, 0.2, -0.1, 0.2, 1e-4]; // sigma = -0.1 -> prog_0 fails first
        match run_ode(&cm_fast, &bad_params, &cfg, None, None) {
            Err(SimError::NegativePropensity { transition, .. }) => {
                assert_eq!(transition, "prog_0");
            }
            other => panic!("expected NegativePropensity on prog_0, got {other:?}"),
        }
    }
}
