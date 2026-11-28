//! Deterministic ODE marginal likelihood `p(y | θ, ODE_skeleton)`, and the
//! per-observation record the ODE prequential is built from.
//!
//! Both walk the trajectory through one function, [`walk_ode_observations`],
//! which holds the snapshot walk, the per-stream bin fold and the bin reset
//! that define what a deterministic trajectory predicts at each observation.
//! A score the prequential reports is therefore the term the likelihood
//! summed.

use std::ops::ControlFlow;

use crate::compiled_model::CompiledModel;
use crate::inference::MultiStreamObsModel;
use crate::inference::particle_filter::PrequentialRecorded;
use crate::rng::StatefulRng;

/// RNG stream for the observation-model draws of an ODE prequential record
/// ([`ode_prequential_recorded`]). Disjoint from the randomized-PIT stream
/// (`prequential::PIT_RNG_STREAM`, 1<<49), so passing one seed to both cannot
/// correlate the predictive draws with the PIT randomization.
pub const ODE_PREDICTIVE_RNG_STREAM: u64 = 1u64 << 50;

/// Evaluate `p(y | θ, ODE_skeleton)` — the deterministic marginal likelihood.
///
/// Integrates the ODE once and sums the observation log-likelihood over the
/// observation times. Flows enter the likelihood real-valued; compartment
/// counts are the snapshot's integer counts, rounded from the real state.
///
/// Callers build `obs_model` once and pass it in, so an evaluation costs one
/// ODE solve and one scoring pass.
///
/// Returns `f64::NEG_INFINITY` if any observation's log-likelihood is
/// non-finite, and stops scoring there; callers handle that as "the model
/// blew up at this θ" without crashing. An `Err` is the trajectory itself
/// failing.
pub fn compute_ode_loglik(
    compiled: &CompiledModel,
    obs_model: &MultiStreamObsModel,
    obs_times: &[f64],
    dt: f64,
    params: &[f64],
    burnin_dt: f64,
) -> Result<f64, crate::error::SimError> {
    let mut total_ll = 0.0;
    let mut blew_up = false;
    walk_ode_observations(
        compiled, obs_model, obs_times, dt, params, burnin_dt,
        |obs_idx, acc, counts| {
            let ll = obs_model.log_likelihood_from_flows_and_counts_real(
                acc, counts, obs_idx, params,
            );
            if !ll.is_finite() {
                blew_up = true;
                return ControlFlow::Break(());
            }
            total_ll += ll;
            ControlFlow::Continue(())
        },
    )?;
    Ok(if blew_up { f64::NEG_INFINITY } else { total_ll })
}

/// The ODE skeleton's predictive at every observation, recorded in the shape
/// the prequential trace builder reads (`prequential::build_trace`) — the
/// deterministic counterpart of a particle filter's
/// [`PrequentialRecorded`].
///
/// Given θ the trajectory `x_t(θ)` is a point, so the one-step-ahead
/// predictive `p(y_t | y_{1:t-1}, θ)` is the observation density at that
/// point, `p(y_t | x_t(θ), θ)`, and conditioning on earlier observations
/// changes nothing. The record therefore carries one state support point per
/// step: `log_liks[k] = [log p(y_t | x_t(θ))]`, the exact term
/// [`compute_ode_loglik`] sums (and the per-stream terms it is the sum of),
/// so the builder's `logsumexp − ln 1` is that term itself, not an estimate.
/// The predictive draws are `samples` independent draws per stream from the
/// observation model at `x_t(θ)`, which is all CRPS, PIT and the interval
/// need; their number does not touch the log score.
///
/// A non-finite term is recorded as it is (the score at that step is `-inf`
/// or NaN) rather than abandoning the walk, so a trace shows which
/// observation the trajectory could not produce. An `Err` is the trajectory
/// itself failing (solver failure, a missing snapshot at an observation
/// time), exactly as for [`compute_ode_loglik`].
///
/// Draws come from `rng`; callers seed it on [`ODE_PREDICTIVE_RNG_STREAM`].
#[allow(clippy::too_many_arguments)]
pub fn ode_prequential_recorded(
    compiled: &CompiledModel,
    obs_model: &MultiStreamObsModel,
    obs_times: &[f64],
    dt: f64,
    params: &[f64],
    burnin_dt: f64,
    samples: usize,
    rng: &mut StatefulRng,
) -> Result<PrequentialRecorded, crate::error::SimError> {
    let n_streams = obs_model.n_streams();
    let mut recorded = PrequentialRecorded {
        obs_times: Vec::with_capacity(obs_times.len()),
        log_liks: Vec::with_capacity(obs_times.len()),
        stream_names: obs_model.stream_names(),
        per_stream_log_liks: Vec::with_capacity(obs_times.len()),
        per_stream_samples: Vec::with_capacity(obs_times.len()),
        // No held-out value reaches the ODE prequential: the forecast that
        // binds them runs the bootstrap filter only (ODE forecasts are
        // refused), so this record holds no stop's scoring likelihood.
        per_stream_held_out_log_liks: Vec::new(),
        // The one support point is the trajectory, which no step failure
        // kills: an error of the trajectory fails the whole record.
        dead: Vec::with_capacity(obs_times.len()),
    };
    walk_ode_observations(
        compiled, obs_model, obs_times, dt, params, burnin_dt,
        |obs_idx, acc, counts| {
            let per_stream = obs_model.log_likelihood_per_stream_from_flows_and_counts_real(
                acc, counts, obs_idx, params,
            );
            // The joint is the sum of the per-stream terms — the same sum
            // `log_likelihood_from_flows_and_counts_real` takes.
            let joint: f64 = per_stream.iter().sum();
            let mut draws: Vec<Vec<f64>> = vec![Vec::with_capacity(samples); n_streams];
            for _ in 0..samples {
                let y = obs_model.sample_from_flows_and_counts_real(
                    acc, counts, obs_idx, params, rng,
                );
                for (si, v) in y.into_iter().enumerate() {
                    draws[si].push(v);
                }
            }
            recorded.obs_times.push(obs_times[obs_idx]);
            recorded.log_liks.push(vec![joint]);
            recorded.per_stream_log_liks.push(per_stream.into_iter().map(|v| vec![v]).collect());
            recorded.per_stream_samples.push(draws);
            recorded.dead.push(vec![false]);
            ControlFlow::Continue(())
        },
    )?;
    if recorded.obs_times.len() != obs_times.len() {
        return Err(crate::error::SimError::Validation(format!(
            "internal error: the ODE walk recorded {} of {} observations",
            recorded.obs_times.len(), obs_times.len())));
    }
    Ok(recorded)
}

/// Integrate the ODE skeleton at θ and visit each observation in order:
/// `visit(obs_idx, acc, counts)` sees the per-Interval-stream bins folded
/// over that observation's interval and the snapshot's integer counts, and
/// returns `Break` to stop the walk early (`Ok(())` then). The bins are
/// reset after each visit, per stream, as the likelihood requires.
fn walk_ode_observations(
    compiled: &CompiledModel,
    obs_model: &MultiStreamObsModel,
    obs_times: &[f64],
    dt: f64,
    params: &[f64],
    burnin_dt: f64,
    mut visit: impl FnMut(usize, &[f64], &[i64]) -> ControlFlow<()>,
) -> Result<(), crate::error::SimError> {
    use crate::config::OdeConfig;

    // `obs_times` must be the model's own union axis: the loop below scores
    // `obs_model` by position along it.
    obs_model.check_axis(obs_times).map_err(crate::error::SimError::Validation)?;

    let model_sim = &compiled.model.simulation;
    let ode_cfg = OdeConfig {
        t_start: model_sim.t_start,
        t_end: model_sim.t_end,
        dt,
    };
    // Coarse burn-in: larger steps on the unscored warm-up
    // `[t_start, first_obs)`. `run_ode` treats `burnin_dt <= dt` as inactive
    // and takes the fine path, so `Some` is passed unconditionally. The
    // gradient path derives the same split from `obs_times` itself.
    let coarse = obs_times
        .first()
        .map(|&cond_from| crate::ode::CoarseBurnin { burnin_dt, cond_from });
    let traj = crate::ode::run_ode(compiled, params, &ode_cfg, None, coarse)?;

    // Each snapshot's `flows` are accumulated since the previous snapshot,
    // with a reset at every output time in `model.output.times`. On a fine
    // output grid (a daily one, say) the per-snapshot flow covers one output
    // interval, not the interval since the last observation.
    //
    // So, as the particle filters do, the walk sums flows over every snapshot
    // into a running vector, hands it to the observation model at each
    // observation time and resets it. `incidence(infect[s,a])` is then the
    // flow since the last observation however fine the output schedule is.
    let n_transitions = traj
        .snapshots
        .first()
        .map(|s| s.flows.len())
        .unwrap_or(0);
    // The ODE backend records real-valued flow (continuous `rate·dt`, never
    // rounded), so the running accumulators are `f64`: a sub-unit flow (a slow
    // transition such as TB reactivation) must survive into the likelihood
    // rather than quantize to 0 → `-∞`.
    let mut cum_flows: Vec<f64> = vec![0.0; n_transitions];
    // One bin per Interval stream, folded once per observation interval and
    // reset per stream, through the same `MultiStreamObsModel` fold and reset
    // as the particle filters (their `_real` variants).
    let mut acc: Vec<f64> = vec![0.0; obs_model.n_interval_streams()];
    let mut next_obs_idx = 0;
    let n_obs = obs_times.len();

    for (snap_idx, snap) in traj.snapshots.iter().enumerate() {
        // The simulator emits a snapshot at t_start with zero flow; from
        // index 1 onward the flow vector is the per-interval accumulation.
        if snap_idx > 0 {
            for (i, &f) in snap.flows.as_real().iter().enumerate() {
                cum_flows[i] += f;
            }
        }

        // `while`, so that two observation times equal to within the
        // tolerance are both scored at this snapshot.
        while next_obs_idx < n_obs
            && (snap.t - obs_times[next_obs_idx]).abs() < 1e-9
        {
            // Fold this interval's per-transition `cum_flows` into the
            // per-stream `acc` before scoring, which reads `acc`.
            obs_model.fold_into_acc_real(&cum_flows, &mut acc);
            if visit(next_obs_idx, &acc, &snap.int_state.counts).is_break() {
                return Ok(());
            }
            // `cum_flows` is zeroed whole; of the `acc` bins, only those of
            // Interval streams whose reset falls at this union index are.
            cum_flows.fill(0.0);
            obs_model.reset_due_acc_real(next_obs_idx, &mut acc);
            next_obs_idx += 1;
        }

        // A snapshot past the next observation time without a match means
        // the model's output schedule does not include that time.
        if next_obs_idx < n_obs && snap.t > obs_times[next_obs_idx] + 1e-9 {
            return Err(crate::error::SimError::Validation(format!(
                "ODE trajectory has no snapshot at obs time {} (snap.t = \
                 {} overshot it). The model's [output] schedule must \
                 include every observation time; declare an explicit \
                 `output {{ at = [...] }}` block aligned to the data, or \
                 ensure the regular schedule's step divides obs intervals.",
                obs_times[next_obs_idx], snap.t,
            )));
        }
    }

    if next_obs_idx < n_obs {
        return Err(crate::error::SimError::Validation(format!(
            "ODE trajectory ended at t = {} before reaching obs time {}; \
             the model's simulate.to must extend at least to the last \
             obs time",
            traj.snapshots.last().map(|s| s.t).unwrap_or(f64::NAN),
            obs_times[next_obs_idx],
        )));
    }
    Ok(())
}
