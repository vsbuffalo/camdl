//! Inference module: particle filter, IF2, PMMH, PGAS.
//!
//! The filter-based algorithms program against two core traits:
//!   `ProcessModel`      — advance state one dt (any simulation backend)
//!   `ObservationModel`  — log p(y | state, θ) for particle weighting
//! PGAS takes the `CompiledModel` itself.
//!
//! Algorithms:
//!   bootstrap filter  — `bootstrap_filter`, using ProcessModel + ObservationModel
//!   IF2               — iterated filtering (MLE via perturbed PF)
//!   PGAS              — Particle Gibbs with Ancestor Sampling (default Bayesian path)
//!   PMMH              — Particle Marginal Metropolis-Hastings (Bayesian; prefer PGAS for long series)

pub mod numerics;
pub mod degeneracy;
pub mod traits;
pub mod obs_loglik;
pub mod resampling;
pub mod particle_filter;
pub mod restart;
pub mod ancestor_trace;
pub mod if2;
pub mod types;
pub mod obs_attempt;  // what the ensemble managed at one observation
pub mod obs_model;
pub mod multi_stream_obs;
pub mod chain_binomial_process;
pub mod prior;
pub mod hierarchical;
pub mod reparam;         // compiled fit reparameterizations, LU det, validation
pub mod parameter_plan;  // z ↔ model parameters for one resolved fit
pub mod pmmh;
pub mod pgas;
pub mod pgas_grad;
pub mod pgas_init;  // X₀ from an unconditional SMC pass
pub mod pgas_unscored;  // refuses an estimated parameter the θ-move cannot score
pub mod nuts;
pub mod linalg;
pub mod diagnostic;
pub mod convergence;  // Vehtari et al. 2021 rank-normalized R̂ / ESS
pub mod prequential;
pub mod ode_loglik;
pub mod ode_grad;
pub mod gradient_capability;
#[cfg(feature = "ode")]
pub mod deterministic;
#[cfg(test)]
mod nuts_target_tests;  // the per-parameter NUTS target against analytic densities

// Re-exports
pub use types::{ParticleState, ParticleSwarm};
pub use obs_loglik::{negbin_logpmf, normal_logpdf, discretized_normal_logpmf, normal_cdf, normal_quantile};
pub use particle_filter::{bootstrap_filter, bootstrap_filter_recording_at, PrequentialStops};
pub use traits::{ProcessModel, ObservationModel, Resettable, SMCConfig, InferenceConfig};
pub use chain_binomial_process::ChainBinomialProcess;
pub use multi_stream_obs::{
    dense_cells, BindReport, BoundObs, Finding, MultiStreamObsModel, NullObsModel,
    ObsCell, Period, Severity, StreamTimes,
};
pub use prior::Prior;
pub use ode_loglik::{compute_ode_loglik, ode_prequential_recorded, ODE_PREDICTIVE_RNG_STREAM};

/// Whether a log-likelihood is not a finite value a fit can rest on: the
/// whole-fit backstop against a fit whose every chain stayed at `-inf`.
///
/// A fit is *degenerate* when not one surviving chain reached a finite
/// log-likelihood. Callers pass the best (largest) loglik a chain
/// reached: the MAP loglik for PMMH, the clean-eval winner loglik
/// for IF2, the winner of a gradient optimizer, the best complete-data
/// sweep for PGAS. When that best is non-finite the Metropolis ratio is
/// stuck (`-inf - (-inf) = NaN`, which never accepts) or the whole
/// reachable surface is `-inf`; without the check the run would complete
/// with a degenerate posterior and exit 0.
///
/// The test is on `best_loglik` alone because it is the quantity every
/// method has. A zero acceptance rate adds nothing for a Metropolis–Hastings
/// sampler (a finite `best_loglik` can only be reached by evaluating a
/// finite loglik, which starts or moves the MAP), and IF2 has no acceptance
/// rate. Because a driver passes the global best (the maximum across
/// surviving chains), `no_finite_anchor(global_best)` is exactly "every
/// surviving chain has no finite anchor"; a single finite chain (for
/// example with mixed inits, some ruled out) makes the global best finite
/// and the fit proceeds.
#[inline]
pub fn no_finite_anchor(best_loglik: f64) -> bool {
    !best_loglik.is_finite()
}

/// The Metropolis accept decision from the log acceptance ratio `log_alpha` and
/// the log of a Uniform(0,1) draw `u_ln` (both on the log scale).
///
/// The raw comparison `u_ln < log_alpha` is the correct Metropolis–Hastings
/// decision in every case by IEEE-754 semantics, which a
/// `log_alpha.is_finite()` guard is not. A chain at a legitimately −∞ start (a
/// θ predicting extinction) that proposes a finite θ has
/// `log_alpha = finite − (−∞) = +∞`; its true accept probability is
/// min(1, e^{+∞}) = 1, so it must accept (the escape). `u_ln < +∞` is always
/// true → accept. Moving to −∞ gives `log_alpha = −∞` → `u_ln < −∞` is false
/// → reject. Both −∞ gives `log_alpha = NaN` → any comparison with NaN is
/// false → reject (no information). An `is_finite()` guard rejects the `+∞`
/// escape, so a chain started at −∞ could never move.
///
/// PMMH and PGAS both call it, so it lives here rather than in either.
#[inline]
pub fn mh_accept(log_alpha: f64, u_ln: f64) -> bool {
    u_ln < log_alpha
}


#[cfg(test)]
mod mh_accept_tests {
    use super::mh_accept;

    /// gh#334: a chain sitting at a legitimately −∞ start (a θ predicting
    /// epidemic extinction) must be able to escape to a finite proposal. That
    /// move has `log_alpha = finite − (−∞) = +∞`, whose true Metropolis accept
    /// probability is min(1, e^{+∞}) = 1, so it must always accept. A
    /// `log_alpha.is_finite()` guard rejects exactly this move, trapping a
    /// −∞-init chain forever.
    #[test]
    fn escapes_from_neg_inf_start_to_finite() {
        assert!(mh_accept(f64::INFINITY, (0.5f64).ln()), "must accept the +∞ escape");
        assert!(mh_accept(f64::INFINITY, f64::NEG_INFINITY), "must accept the escape even at u→0");
    }

    /// The other non-finite cases stay correct by IEEE comparison semantics:
    /// moving to −∞ (`log_alpha = −∞`) rejects; both −∞ (`log_alpha = NaN`)
    /// rejects (no information to move on).
    #[test]
    fn rejects_move_to_neg_inf_and_nan() {
        assert!(!mh_accept(f64::NEG_INFINITY, (0.5f64).ln()), "must not move to −∞");
        assert!(!mh_accept(f64::NAN, (0.5f64).ln()), "NaN ratio must reject");
    }

    #[test]
    fn finite_ratio_is_standard_metropolis() {
        assert!(mh_accept(0.5, -1.0), "ln(u)=−1 < 0.5 accepts");
        assert!(!mh_accept(-2.0, -1.0), "ln(u)=−1 is not < −2.0");
    }
}
