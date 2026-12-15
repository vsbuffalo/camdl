//! Particle Marginal Metropolis-Hastings (PMMH) — Bayesian posterior
//! sampling via MCMC with particle filter likelihood estimation.
//!
//! Andrieu, Doucet & Holenstein (2010).
//!
//! PMMH wraps a standard Metropolis-Hastings sampler around the bootstrap
//! particle filter: at each MCMC step, propose θ' from a random walk on
//! the transformed scale, run the PF at θ' to get an unbiased estimate
//! of log p(y|θ'), then accept/reject via the MH ratio. The PF estimate
//! is noisy but unbiased, which is sufficient for the MCMC to target the
//! exact posterior (pseudo-marginal property).
//!
//! Key differences from IF2:
//! - No cooling schedule — each PF runs at fixed θ.
//! - No parameter perturbation inside the PF.
//! - Acceptance/rejection step gives valid posterior samples.
//! - Optional adaptive proposal covariance (Haario et al. 2001).

use serde::{Serialize, Deserialize};
use crate::rng::StatefulRng;
use crate::error::SimError;
use super::parameter_plan::{DecodeOutcome, ParameterPlan};
pub use super::prior::Prior;

// ── Configuration ──────────────────────────────────────────────────

/// PMMH configuration.
pub struct PMMHConfig {
    pub n_steps: usize,
    pub n_particles: usize,
    pub dt: f64,
    /// Initial proposal SD on the transformed scale (diagonal: one per estimated param).
    pub proposal_sd: Vec<f64>,
    /// Enable adaptive Metropolis (Haario et al. 2001).
    pub adapt: bool,
    /// Start adapting after this many steps.
    pub adapt_start: usize,
    /// End of the warm-up window: the first step at which the transition
    /// kernel is frozen. Adaptation (both the Robbins–Monro global scale λ
    /// and the Haario shape term) runs while `step < adapt_stop` and stops
    /// there; every later step proposes from the fixed kernel warm-up left
    /// behind. Freezing is not a reversion to the initial diagonal: the
    /// learned Cholesky factor and the learned λ keep being *used*, they stop
    /// being *updated*.
    ///
    /// Counted in absolute steps, on the same axis as `adapt_start`,
    /// `burn_in` and [`PMMHResumeState::completed_steps`], so a chain resumed
    /// past the boundary never adapts again and one resumed inside it
    /// continues to the same boundary.
    ///
    /// It is a field of its own because neither of the other two can serve.
    /// `adapt_start` is where the *shape* term switches on, not an end.
    /// `burn_in` selects which draws are discarded from the output; the CLI
    /// sets `adapt_stop = burn_in` (warm-up is the discarded prefix, as in
    /// Stan), but that is the caller's policy, and the sampler has to
    /// be able to express "adapt for the whole run" (what the adaptation
    /// tests need) without also changing which draws are kept.
    pub adapt_stop: usize,
    /// Record every `thin`-th step.
    pub thin: usize,
    /// Discard first `burn_in` steps from output.
    pub burn_in: usize,
}

impl super::traits::InferenceConfig for PMMHConfig {
    fn n_particles(&self) -> usize { self.n_particles }
    fn dt(&self) -> f64 { self.dt }
}

// ── Output types ───────────────────────────────────────────────────

/// One recorded MCMC step.
#[derive(Clone, Debug)]
pub struct PMMHStep {
    pub step: usize,
    /// Parameter values on the natural scale (full param vector).
    pub params: Vec<f64>,
    /// PF log-likelihood estimate.
    pub log_likelihood: f64,
    /// Log prior density.
    pub log_prior: f64,
    pub accepted: bool,
}

/// Result of a PMMH run.
pub struct PMMHResult {
    pub steps: Vec<PMMHStep>,
    pub acceptance_rate: f64,
    pub n_steps: usize,
    /// MAP (highest posterior) parameter set.
    pub map_params: Vec<f64>,
    pub map_loglik: f64,
    pub map_log_posterior: f64,
    /// Resume state for chain continuation. Populated at end of every run.
    pub resume_state: PMMHResumeState,
    /// Steps on which the Robbins–Monro scale sat at `LOG_SCALE_MIN`.
    ///
    /// Non-zero means the adaptation was chasing an acceptance rate no scale
    /// attains, so the proposal was as narrow as the sampler permits and those
    /// draws do not cover the posterior. The caller reports it
    /// (`DiagnosticKind::ScaleAtFloor`) and persists it; `run_pmmh` prints
    /// nothing.
    pub steps_at_scale_floor: usize,
    /// The Robbins–Monro global scale λ the run finished with: the λ every
    /// kept draw was proposed under, since adaptation stops at
    /// [`PMMHConfig::adapt_stop`].
    ///
    /// λ multiplies a proposal already scaled to the estimated posterior
    /// covariance by the optimal 2.38²/d factor, so λ = 1 is the optimum by
    /// construction and the distance from 1 is a statement about the run: a
    /// final λ of 1e-3 means the chain sampled with a proposal a thousand
    /// times narrower than the covariance it was scaling, and posterior
    /// traversal time grows as λ⁻². The caller reports it, and a finding when
    /// [`scale_is_far_from_optimum`] holds (`DiagnosticKind::
    /// ScaleFarFromOptimum`). 1.0 when `adapt = false`,
    /// where no scale multiplies the configured diagonal.
    pub final_scale: f64,
    /// Steps on which this call adapted the scale: the part of the warm-up
    /// window ([`PMMHConfig::adapt_stop`]) it covered. The denominator of
    /// `steps_at_scale_floor`. 0 when `adapt = false`, and for a call resumed
    /// past the end of warm-up.
    pub warmup_steps: usize,
    /// The acceptance rate the Robbins–Monro adaptation drives toward at this
    /// dimension ([`target_acceptance`]). The adaptation chases it only when
    /// `adapt = true`.
    pub target_accept: f64,
    /// Number of proposals rejected before prior/filter evaluation because a
    /// joint-mapped target decoded outside its narrower fit box (exact
    /// rejection; 0 when no selected map has boxed targets).
    pub n_out_of_box_rejections: usize,
}

/// Serializable chain state for `--resume`. Saved to `chain_N/resume_state.bin`
/// via bincode at end of every PMMH run, enabling continuation without
/// re-doing burn-in or adaptive proposal warm-up.
#[derive(Clone, Serialize, Deserialize)]
pub struct PMMHResumeState {
    /// Config hash — only resume if the statistical problem matches.
    pub config_hash: String,
    /// Parameterization plan fingerprint — exact resume requires a matching
    /// selection of reparameterizations and active variable ordering.
    pub plan_fingerprint: String,
    /// Number of MCMC steps completed (resume starts from here).
    pub completed_steps: usize,
    /// Current parameter values (natural scale, full model param vector).
    pub params: Vec<f64>,
    /// Current transformed parameters (unconstrained scale).
    pub transformed: Vec<f64>,
    /// Estimated parameter names (for reordering on resume).
    pub param_names: Vec<String>,
    /// Current PF log-likelihood estimate.
    pub current_ll: f64,
    /// Current log prior density.
    pub current_log_prior: f64,
    /// Number of accepted proposals so far.
    pub n_accepted: usize,
    /// Of `n_accepted`, those at or past `burn_in`: the numerator of
    /// [`PMMHResult::acceptance_rate`], whose denominator counts every
    /// post-burn-in step of the chain, those of the run it resumes included.
    pub n_accepted_post_burn: usize,
    /// Cumulative out-of-box rejections across this chain's steps.
    pub n_out_of_box_rejections: usize,
    /// Adaptive proposal state (None if adapt=false).
    pub adaptive: Option<AdaptiveProposal>,
    /// MAP parameter values.
    pub map_params: Vec<f64>,
    /// MAP log-likelihood.
    pub map_loglik: f64,
    /// MAP log-posterior.
    pub map_log_posterior: f64,
}

// ── Adaptive proposal: Haario covariance + Robbins–Monro global scaling ──
//
// The proposal is θ' = θ + λ·L·z (z ~ N(0, I)). Two things adapt, and they are
// complementary:
//
//   * L, the covariance *shape* (orientation + relative widths), learned
//     online from the empirical covariance of visited states
//     (Haario, Saksman & Tamminen 2001, "An adaptive Metropolis algorithm",
//     *Bernoulli* 7(2):223–242).
//
//   * λ, a scalar *global scale*, adapted by Robbins–Monro stochastic
//     approximation toward a target acceptance rate (see `adapt_scale`).
//
// Why both: Haario learns the shape from movement, so a chain stuck at 0%
// acceptance (a too-large initial scale) has ~zero visited covariance and
// cannot recover from the shape term alone. The Robbins–Monro scale adapts
// from the accept/reject signal itself, which is informative even when the
// chain is frozen, so it shrinks λ until proposals land. This is the standard
// construction of Andrieu & Thoms (2008, "A tutorial on adaptive MCMC",
// *Stat. Comput.* 18:343–373) and Roberts & Rosenthal (2009, "Examples of
// Adaptive MCMC", *JCGS* 18(2):349–367).
//
// Both stop together at `PMMHConfig::adapt_stop`: adaptation is a warm-up
// activity, and the draws a run keeps are produced by the one kernel warm-up
// arrived at. Adapting into the sampling phase means the kept draws come from
// a proposal that is still moving under them, and (because the Robbins–Monro
// recursion may have no root under a pseudo-marginal likelihood, which is why
// `LOG_SCALE_MIN` exists) moving in one direction for as long as the run is
// allowed to continue, so the drift is bounded by the run length rather than
// by the warm-up budget. Freezing also puts this sampler on the usual footing
// (adapt over a warm-up period, then sample) as in Stan, where "when
// adaptation is engaged … the warmup period is split into three stages"
// (Stan Development Team, *Stan Reference Manual*, "HMC algorithm parameters:
// automatic parameter tuning"), and it makes the adaptation finite, which is a
// sufficient condition for ergodicity in its own right rather than one that
// has to be argued from diminishing adaptation.

// Compact region for the Robbins–Monro global scale: log λ is projected onto
// [`LOG_SCALE_MIN`, `LOG_SCALE_MAX`] after every update, so λ ∈ [4.5e-5, 1.5e2].
//
// Why a bound at all. Robbins–Monro converges to a *root* of
// g(λ) = E[accept | λ] − a*. Under a noisy (pseudo-marginal) likelihood that
// root need not exist, because acceptance does not go to 1 as the step goes to
// 0. Take the standard model of particle-filter likelihood noise,
// log L̂ − log L ~ N(−σ²/2, σ²) drawn independently at every evaluation (Pitt,
// Silva, Giordani & Kohn 2012, *J. Econometrics* 171(2):134–151; Doucet, Pitt,
// Deligiannidis & Kohn 2015, *Biometrika* 102(2):295–313). The chain's own
// noise term is then stationary at N(+σ²/2, σ²), the proposal's is
// N(−σ²/2, σ²), and in the λ → 0 limit (where the θ-move contributes nothing)
// acceptance → E[min(1, e^X)] with X ~ N(−σ², 2σ²), which evaluates to
// 2Φ(−σ/√2): a vanishing step cannot beat a current state whose likelihood
// estimate came out high by chance. At σ = 2 that is 15.7%, below the
// a* = 26.8% target at d = 6, and the θ-move only lowers it further. So
// g(λ) < 0 at every λ and the recursion has nothing to converge to. Vanishing
// gain does not save it: γ_t → 0 but Σγ_t = ∞ is exactly the Robbins–Monro
// condition, so the drift accumulates as log λ ≈ −(a* − a)·T^0.4/0.4, which at
// T = 200k and a = 15% is λ ≈ 1e-17.
//
// Projecting the adaptation onto a compact set is the standard truncation
// device for stochastic approximation whose root may not exist or may lie
// outside the region of interest (Andrieu & Thoms 2008, "A tutorial on adaptive
// MCMC", *Stat. Comput.* 18:343–373, §3), and it is also the simplest way to
// satisfy the *containment* condition that adaptive-MCMC ergodicity needs
// alongside diminishing adaptation (Roberts & Rosenthal 2007, *J. Appl. Probab.*
// 44:458–475). `pgas.rs` does the same for its own Robbins–Monro
// scale (`log_proposal_sd.clamp(-20.0, 5.0)`).
//
// Why the floor is −10 here and −20 there: the two quantities have different
// units. `pgas`'s `log_proposal_sd` is an *absolute* per-parameter proposal SD
// on the transformed scale, so it must be free to reach genuinely tiny widths.
// This `log_scale` is a *relative* multiplier on a proposal that is already
// scaled to the estimated posterior covariance by the optimal 2.38²/d factor,
// so λ = 1 is the optimum by construction. λ = 4.5e-5 proposes steps 2×10⁴
// times narrower than that optimum (posterior traversal time scales as λ⁻², so
// ~5×10⁸ times slower), which no legitimate tuning ever wants, while still
// leaving room for the scale adaptation to correct an initial diagonal
// `proposal_sd` that overshoots by up to four orders of magnitude.
//
// The bound also puts a floor on the *composite* proposal width. Haario's
// εI term (`update_cholesky`) floors the shape term's SD at √ε = 1e-3, but λ
// multiplies that term, so without a bound on λ the composite width would have
// no floor.
pub const LOG_SCALE_MIN: f64 = -10.0;
pub const LOG_SCALE_MAX: f64 = 5.0;

/// How far λ may drift from 1 before a run is reported as badly scaled: a
/// factor of [`SCALE_DEVIATION_FACTOR`] either way.
///
/// λ = 1 is the optimum by construction (it multiplies a proposal already
/// scaled to the estimated posterior covariance by 2.38²/d), so the departure
/// from 1 is what matters, in either direction. The factor is 3 because
/// posterior traversal time scales as λ⁻² in the small-step diffusion limit
/// (Roberts, Gelman & Gilks 1997, *Ann. Appl. Probab.* 7(1):110–120), so a
/// factor of 3 already costs an order of magnitude in mixing, while a factor
/// of 2 is inside the range a converging adaptation legitimately passes
/// through.
///
/// This catches the case the [`LOG_SCALE_MIN`] floor warning misses: that
/// warning fires only when λ reaches the bound, and a run can finish far from
/// 1 without ever touching it (`tests/pmmh_scale_collapse.rs` has such a run).
pub const SCALE_DEVIATION_FACTOR: f64 = 3.0;

/// Whether the Robbins–Monro global scale sits more than
/// [`SCALE_DEVIATION_FACTOR`] away from its λ = 1 optimum, in either
/// direction. Below: the chain sampled far more narrowly than its own
/// covariance estimate. Above: far more widely.
pub fn scale_is_far_from_optimum(lambda: f64) -> bool {
    // A non-finite λ is not near 1 either: no comparison against NaN holds, so
    // the range does not contain it and the scale is reported.
    !(1.0 / SCALE_DEVIATION_FACTOR..=SCALE_DEVIATION_FACTOR).contains(&lambda)
}

/// The acceptance rate the Robbins–Monro scale adaptation targets for `d`
/// estimated parameters: `0.234 + 0.206/d` ([`AdaptiveProposal::target_accept`]
/// explains the interpolation).
pub fn target_acceptance(d: usize) -> f64 {
    0.234 + 0.206 / d.max(1) as f64
}

/// Running mean + covariance via Welford's online algorithm, a Cholesky factor
/// for sampling N(0, Σ) (the Haario *shape* term), and a Robbins–Monro global
/// scale (the `log_scale` term — see [`AdaptiveProposal::adapt_scale`]).
#[derive(Clone, Serialize, Deserialize)]
pub struct AdaptiveProposal {
    d: usize,
    n: usize,
    mean: Vec<f64>,
    /// Sum of outer products of deviations: M₂[i*d+j]
    m2: Vec<f64>,
    /// Cholesky factor L such that L Lᵀ = scaled covariance.
    /// Row-major, lower-triangular. Updated every `chol_interval` steps.
    chol: Vec<f64>,
    chol_interval: usize,
    steps_since_chol: usize,
    /// Whether Cholesky has been computed at least once.
    chol_valid: bool,
    /// Log of the Robbins–Monro global scale λ = exp(log_scale). Starts at 0
    /// (λ = 1) and is driven toward the target acceptance by [`adapt_scale`].
    /// `serde(default)` = 0.0: a checkpoint without the field resumes at the
    /// neutral scale.
    #[serde(default)]
    log_scale: f64,
}

impl AdaptiveProposal {
    fn new(d: usize) -> Self {
        AdaptiveProposal {
            d,
            n: 0,
            mean: vec![0.0; d],
            m2: vec![0.0; d * d],
            chol: vec![0.0; d * d],
            chol_interval: 100,
            steps_since_chol: 0,
            chol_valid: false,
            log_scale: 0.0,
        }
    }

    /// The Robbins–Monro global scale λ = exp(log_scale) applied to every
    /// perturbation. 1.0 until [`adapt_scale`](Self::adapt_scale) moves it.
    fn scale(&self) -> f64 {
        self.log_scale.exp()
    }

    /// Target acceptance rate for the scale adaptation. The asymptotically
    /// optimal random-walk-Metropolis acceptance is 0.234 as d → ∞ (Roberts,
    /// Gelman & Gilks 1997, "Weak convergence and optimal scaling of random
    /// walk Metropolis algorithms", *Ann. Appl. Probab.* 7(1):110–120), rising
    /// to ≈0.44 for d = 1. Interpolate `0.234 + 0.206/d` so a 1–2 parameter fit
    /// targets the higher low-dimensional optimum.
    fn target_accept(&self) -> f64 {
        target_acceptance(self.d)
    }

    /// Robbins–Monro update of the global scale from one accept/reject outcome.
    ///
    /// This is stochastic approximation (Robbins & Monro 1951, "A Stochastic
    /// Approximation Method", *Ann. Math. Statist.* 22(3):400–407) applied to
    /// adaptive MCMC. The target is the scale λ whose expected acceptance equals
    /// `a*`, i.e. the root of `g(λ) = E[accept | λ] − a* = 0`. `a(λ)` is
    /// not available in closed form, but each step's `accepted` indicator is a
    /// noisy one-sample estimate of it, which is exactly what Robbins–Monro
    /// consumes. On the log scale (to keep λ > 0):
    ///
    /// ```text
    ///   log λ ← log λ + γ_t · (accepted − a*)
    /// ```
    ///
    /// Accept above target → λ grows (bolder steps); below → λ shrinks. The gain
    /// `γ_t = (t+1)^(−κ)`, κ = 0.6 ∈ (½, 1], satisfies the Robbins–Monro
    /// conditions Σγ_t = ∞ (λ can travel from any start to the root) and
    /// Σγ_t² < ∞ (the measurement noise is summable, so it converges). The
    /// vanishing gain is also the *diminishing adaptation* that keeps the
    /// adaptive chain ergodic (Roberts & Rosenthal 2007, "Coupling and
    /// ergodicity of adaptive MCMC", *J. Appl. Probab.* 44:458–475).
    ///
    /// A chain stuck at 0% acceptance has `(accepted − a*) = −a* < 0` every
    /// step, so log λ decreases monotonically: the scale shrinks with no
    /// dependence on the chain ever moving, breaking the deadlock the Haario
    /// covariance term cannot (it needs movement to learn a shape).
    fn adapt_scale(&mut self, accepted: bool, step: usize) {
        let gamma = ((step + 1) as f64).powf(-0.6);
        let accept_indicator = if accepted { 1.0 } else { 0.0 };
        // Projected onto the compact region (see `LOG_SCALE_MIN`). Projecting
        // here rather than at read time keeps `log_scale` itself bounded, so a
        // chain that later starts accepting climbs off the floor in a few
        // steps instead of having to unwind an arbitrarily deep excursion.
        // A deserialized `log_scale` outside the region is brought back in by
        // the first update.
        self.log_scale = (self.log_scale + gamma * (accept_indicator - self.target_accept()))
            .clamp(LOG_SCALE_MIN, LOG_SCALE_MAX);
    }

    /// Whether the Robbins–Monro scale is pinned at the bottom of its compact
    /// region. True means the adaptation is chasing an acceptance rate that no
    /// scale attains; under a particle-filter likelihood, that the estimator
    /// is too noisy for the target. Counted into
    /// `PMMHResult::steps_at_scale_floor`.
    fn at_scale_floor(&self) -> bool {
        self.log_scale <= LOG_SCALE_MIN
    }

    /// Update running statistics with a new sample (on transformed scale).
    fn update(&mut self, x: &[f64]) {
        self.n += 1;
        let n = self.n as f64;
        let d = self.d;

        // Welford: delta = x - old_mean, update mean, then
        // M₂ += (x - old_mean)(x - new_mean)ᵀ, which is symmetric because
        // x - new_mean = (x - old_mean)·(n-1)/n.
        let mut delta = vec![0.0; d];
        for i in 0..d {
            delta[i] = x[i] - self.mean[i];
            self.mean[i] += delta[i] / n;
        }
        for i in 0..d {
            let delta2_i = x[i] - self.mean[i];
            for j in 0..d {
                self.m2[i * d + j] += delta[i] * (x[j] - self.mean[j]);
                let _ = delta2_i;
            }
        }

        self.steps_since_chol += 1;
        if self.steps_since_chol >= self.chol_interval && self.n > self.d {
            self.update_cholesky();
        }
    }

    /// Recompute Cholesky of the scaled proposal covariance:
    /// Σ_prop = (2.38² / d) × Cov + ε × I
    fn update_cholesky(&mut self) {
        let d = self.d;
        let n = self.n as f64;
        let scale = 2.38_f64.powi(2) / d as f64;
        let eps = 1e-6;

        // Build scaled covariance + regularization
        let mut a = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                a[i * d + j] = scale * self.m2[i * d + j] / (n - 1.0);
            }
            a[i * d + i] += eps;
        }

        // Cholesky decomposition
        match super::linalg::cholesky_lower(&a, d) {
            Ok(l) => {
                self.chol.copy_from_slice(&l);
                self.chol_valid = true;
            }
            Err(e) => crate::run_notes::record(crate::run_notes::RunNote::NotPositiveDefinite(e)),
        }
        // If Cholesky fails (not expected with the ε regularization), the old
        // factor is kept and a run note records the failure.

        self.steps_since_chol = 0;
    }

    /// Sample a proposal perturbation: Δθ ~ N(0, Σ_prop).
    /// Returns the perturbation vector (on transformed scale).
    /// Falls back to diagonal if Cholesky isn't ready yet.
    fn sample_perturbation(&self, rng: &mut StatefulRng, fallback_sd: &[f64]) -> Vec<f64> {
        let d = self.d;
        let z: Vec<f64> = (0..d).map(|_| rng.normal()).collect();

        if self.chol_valid {
            // Δ = L × z
            let mut delta = vec![0.0; d];
            for i in 0..d {
                for j in 0..=i {
                    delta[i] += self.chol[i * d + j] * z[j];
                }
            }
            delta
        } else {
            // Diagonal fallback
            z.iter().zip(fallback_sd).map(|(&zi, &sd)| zi * sd).collect()
        }
    }
}

#[cfg(test)]
mod adaptive_scale_tests {
    use super::AdaptiveProposal;

    /// gh#347: the Robbins–Monro global scale must shrink under a persistent
    /// 0%-acceptance deadlock, the property that rescues a chain stuck
    /// at a too-large initial proposal, which the Haario covariance term alone
    /// (learned only from *movement*) cannot. Each all-reject step contributes
    /// `γ_t·(0 − a*) < 0`, so log_scale is monotonically non-increasing and λ
    /// collapses toward 0.
    #[test]
    fn rm_scale_shrinks_under_zero_acceptance_deadlock() {
        let mut ap = AdaptiveProposal::new(2);
        assert_eq!(ap.scale(), 1.0, "λ starts at 1");
        let mut prev = ap.log_scale;
        for step in 0..500 {
            ap.adapt_scale(false, step);
            assert!(ap.log_scale <= prev, "log_scale must be non-increasing under all-reject");
            prev = ap.log_scale;
        }
        assert!(ap.scale() < 0.05,
            "λ must collapse under a 0%-acceptance deadlock, got {}", ap.scale());
    }

    /// The mirror: accepting far above target means the steps are too timid, so
    /// λ must grow to explore faster.
    #[test]
    fn rm_scale_grows_when_accepting_above_target() {
        let mut ap = AdaptiveProposal::new(2);
        for step in 0..200 {
            ap.adapt_scale(true, step);
        }
        assert!(ap.scale() > 1.0, "λ must grow when accepting above target, got {}", ap.scale());
    }

    /// Target acceptance is dimension-aware: 0.234 as d → ∞ (Roberts, Gelman &
    /// Gilks 1997), ≈0.44 for d = 1.
    #[test]
    fn target_accept_is_dimension_aware() {
        assert!((AdaptiveProposal::new(1).target_accept() - 0.44).abs() < 1e-9);
        assert!(AdaptiveProposal::new(2).target_accept() > 0.30);
        assert!(AdaptiveProposal::new(1000).target_accept() < 0.24);
    }
}

// ── Core PMMH algorithm ────────────────────────────────────────────

/// Run PMMH.
///
/// Unlike PF/IF2/PGAS, PMMH takes a closure rather than
/// `ProcessModel`/`ObservationModel` traits, because it wraps a
/// Metropolis-Hastings loop around a black-box likelihood estimator: it needs
/// only that `eval_loglik(params, seed) -> Result<log L̂(θ)>` returns an
/// unbiased estimate, so any estimator (bootstrap PF, a deterministic ODE
/// likelihood) can drive it.
///
/// `eval_loglik` evaluates the likelihood at the given params and returns
/// `Ok(log L̂(θ))`, where `Ok(-∞)` is a legitimate "θ ruled out" result the
/// MH ratio rejects, or `Err(structural)` for a non-recoverable model failure
/// the caller must surface rather than mistake for a ruled-out θ. The
/// closure owns the ruled-out-vs-structural classification
/// (`SimError::is_structural`); `run_pmmh` only propagates. The CLI builds it
/// from `run_quick_pfilter`, or from `compute_ode_loglik` for the ODE `mh`
/// path. Takes `(full_params, pf_seed)`.
///
/// `on_step` optional progress callback: `(step, loglik, accepted, params)`.
// `param_names`: full parameter names, parallel to `base_params` (positional,
// not subset to estimated params). Used to build the name → value env for
// hierarchical prior resolution. When no hierarchical priors are in
// `priors`, this slice can be empty and no lookups happen.
pub fn run_pmmh(
    plan: &ParameterPlan,
    priors: &[Prior],
    base_params: &[f64],
    param_names: &[String],
    config: &PMMHConfig,
    eval_loglik: &dyn Fn(&[f64], u64) -> Result<f64, SimError>,
    seed: u64,
    on_step: Option<&dyn Fn(usize, f64, bool, &[f64])>,
    resume_from: Option<PMMHResumeState>,
    config_hash: String,
) -> Result<PMMHResult, SimError> {
    let d = plan.n_active();
    assert_eq!(plan.n_free(), priors.len(), "one prior per free parameter");
    assert_eq!(d, config.proposal_sd.len(), "one proposal SD per active variable");
    // Whether any prior is hierarchical — determines if we need to
    // build an env. Zero-cost when the model has no hierarchical
    // priors (common case).
    let has_hierarchical = priors.iter().any(|p| matches!(p, Prior::Hierarchical(_)));
    if has_hierarchical {
        assert_eq!(param_names.len(), base_params.len(),
            "param_names must be aligned with base_params for hierarchical priors");
    }

    let start_step;
    let mut current_params: Vec<f64>;
    let mut current_transformed: Vec<f64>;
    let mut current_ll: f64;
    let mut current_log_prior: f64;
    let mut map_log_posterior: f64;
    let mut map_params: Vec<f64>;
    let mut map_loglik: f64;
    let mut adaptive: Option<AdaptiveProposal>;
    let mut n_accepted: usize;
    let mut n_accepted_post_burn: usize;
    let mut n_out_of_box_rejections: usize;
    let mut rng: StatefulRng;

    let current_fingerprint = plan.fingerprint();

    if let Some(state) = resume_from {
        if state.plan_fingerprint != current_fingerprint {
            return Err(SimError::Validation(format!(
                "cannot exact-resume PMMH/MH chain with a different parameterization plan \
                 (saved: {}, current: {}); start a fresh run from the saved canonical point instead",
                state.plan_fingerprint, current_fingerprint
            )));
        }
        start_step = state.completed_steps;
        current_params = state.params;
        n_accepted = state.n_accepted;
        n_accepted_post_burn = state.n_accepted_post_burn;
        n_out_of_box_rejections = state.n_out_of_box_rejections;
        current_ll = state.current_ll;
        current_log_prior = state.current_log_prior;
        adaptive = state.adaptive;
        map_params = state.map_params;
        map_loglik = state.map_loglik;
        map_log_posterior = state.map_log_posterior;

        current_transformed =
            plan.restore(&state.param_names, &state.transformed, &current_params);

        // The model point is the decoding of the restored z, so that the two
        // agree where a saved parameter sat outside its domain.
        match plan
            .decode_checked(&current_transformed, &mut current_params)
            .map_err(SimError::Validation)?
        {
            DecodeOutcome::Valid(_) => {
                if plan.has_joint_blocks() {
                    plan.check_round_trip(&current_transformed, &current_params)
                        .map_err(SimError::Validation)?;
                }
            }
            DecodeOutcome::OutOfBox { map_name, target_name, value, bounds } => {
                return Err(SimError::Validation(format!(
                    "resumed state decodes `{map_name}.{target_name}` = {value} outside its box [{}, {}]",
                    bounds.0, bounds.1
                )));
            }
            DecodeOutcome::CoordinateOverflow => {
                return Err(SimError::Validation(
                    "resumed state coordinates saturated float64 bounds".to_string(),
                ));
            }
        }

        // Derive RNG from seed ^ completed_steps for continuation
        rng = StatefulRng::new(seed ^ start_step as u64);
    } else {
        start_step = 0;
        rng = StatefulRng::new(seed);
        current_params = base_params.to_vec();

        // Current state on transformed scale
        // A start exactly on a bound has no finite z; the fit refuses one
        // before it gets here.
        debug_assert!(!plan.on_an_end(&current_params),
            "a PMMH chain started exactly on a bound");
        current_transformed = plan
            .try_encode(&current_params)
            .map_err(SimError::Validation)?;

        // Initial PF evaluation
        current_ll = eval_loglik(&current_params, seed.wrapping_add(0))?;
        {
            let env = crate::inference::hierarchical::NamedParams {
                names: param_names,
                values: &current_params,
            };
            current_log_prior = priors.iter()
                .zip(plan.prior_points_at(&current_transformed, &current_params).iter())
                .map(|(prior, point)| prior.log_density_env(point, &env))
                .sum();
        }

        // Track MAP
        map_log_posterior = current_ll + current_log_prior;
        map_params = current_params.clone();
        map_loglik = current_ll;

        // Adaptive proposal
        adaptive = if config.adapt {
            let mut ap = AdaptiveProposal::new(d);
            ap.update(&current_transformed);
            Some(ap)
        } else {
            None
        };

        n_accepted = 0;
        n_accepted_post_burn = 0;
        n_out_of_box_rejections = 0;
    }

    // The log determinants at the current point. Decoding into a scratch
    // copy leaves `current_params` as the chain holds it.
    let mut current_log_jacobian: f64 = match plan
        .decode_checked(&current_transformed, &mut current_params.clone())
        .map_err(SimError::Validation)?
    {
        DecodeOutcome::Valid(mp) => mp.log_det(),
        DecodeOutcome::OutOfBox { map_name, target_name, value, bounds } => {
            return Err(SimError::Validation(format!(
                "chain start decodes `{map_name}.{target_name}` = {value} outside its box [{}, {}]",
                bounds.0, bounds.1
            )));
        }
        DecodeOutcome::CoordinateOverflow => {
            return Err(SimError::Validation(
                "chain start coordinates saturated float64 bounds".to_string(),
            ));
        }
    };

    let mut steps = Vec::new();
    // How often the Robbins–Monro scale sat at the bottom of its compact
    // region (`LOG_SCALE_MIN`). Non-zero means the proposal was as narrow as
    // the sampler is allowed to make it, a condition that invalidates the run
    // and that the caller reports (`DiagnosticKind::ScaleAtFloor`).
    let mut steps_at_scale_floor = 0usize;
    // Steps on which adaptation actually ran, i.e. the part of `adapt_stop`'s
    // window this call covered. The denominator for the floor warning: a run
    // that freezes at step 500 of 5,000 can only have sat on the floor for
    // 500 steps, and reporting it against 5,000 would understate it fivefold.
    let mut adapt_steps = 0usize;

    for step in start_step..config.n_steps {
        // Inside the warm-up window? Both adapting quantities (λ and the
        // Haario shape statistics) are updated while this holds and frozen
        // once it does not, so the sampling phase runs one fixed transition
        // kernel. Freezing stops the *updates*, not the *use*: the proposal
        // below still draws through the learned Cholesky factor and still
        // multiplies by the learned λ.
        let adapting = config.adapt && step < config.adapt_stop;

        // Propose: θ' = θ + λ·Δ on transformed scale. Δ is the shape term
        // (Haario Cholesky once learned, else the diagonal proposal_sd); λ is
        // the Robbins–Monro global scale. λ scales both branches and
        // adapts from the first warm-up step (gated on `adapt`, not on
        // `adapt_start`, which gates only the covariance shape), so it can
        // break a 0%-acceptance deadlock during the pre-`adapt_start` phase
        // where the shape term is still the fixed, possibly-too-large diagonal.
        let mut delta = if let Some(ref ap) = adaptive {
            if config.adapt && step >= config.adapt_start {
                ap.sample_perturbation(&mut rng, &config.proposal_sd)
            } else {
                (0..d).map(|i| rng.normal() * config.proposal_sd[i]).collect()
            }
        } else {
            (0..d).map(|i| rng.normal() * config.proposal_sd[i]).collect::<Vec<f64>>()
        };
        if config.adapt {
            if let Some(ref ap) = adaptive {
                let lambda = ap.scale();
                for dz in delta.iter_mut() {
                    *dz *= lambda;
                }
            }
        }

        let proposed_transformed: Vec<f64> = current_transformed.iter()
            .zip(delta.iter())
            .map(|(&z, &dz)| z + dz)
            .collect();

        // The model point of the proposal, and its log determinants.
        let mut proposed_params = current_params.clone();
        let decode_res = plan
            .decode_checked(&proposed_transformed, &mut proposed_params)
            .map_err(SimError::Validation)?;

        let (accepted, proposed_ll, proposed_log_prior, proposed_log_jacobian) = match decode_res {
            DecodeOutcome::OutOfBox { .. } => {
                // Exact rejection before prior and particle-filter evaluation.
                // Later steps derive their PF seed from `seed + step + 1`, so
                // skipping this evaluation leaves the seed schedule unchanged.
                n_out_of_box_rejections += 1;
                (false, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY)
            }
            DecodeOutcome::CoordinateOverflow => {
                // Proposal saturated float64 coordinate bounds (zero density);
                // reject without running the filter.
                (false, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY)
            }
            DecodeOutcome::Valid(mp) => {
                let proposed_log_jacobian = mp.log_det();

                // Log prior at proposed params (env-aware for hierarchical priors;
                // plain variants ignore the env).
                let proposed_log_prior: f64 = {
                    let env = crate::inference::hierarchical::NamedParams {
                        names: param_names,
                        values: &proposed_params,
                    };
                    priors.iter()
                        .zip(plan.prior_points_at(&proposed_transformed, &proposed_params).iter())
                        .map(|(prior, point)| prior.log_density_env(point, &env))
                        .sum()
                };

                // For joint plans, reject zero prior density before running the filter.
                if plan.has_joint_blocks() && proposed_log_prior == f64::NEG_INFINITY {
                    (false, f64::NEG_INFINITY, proposed_log_prior, proposed_log_jacobian)
                } else {
                    // Evaluate the PF at the proposal
                    let pf_seed = seed.wrapping_add(step as u64 + 1);
                    let proposed_ll = eval_loglik(&proposed_params, pf_seed)?;

                    // MH acceptance ratio (log scale)
                    let log_alpha = (proposed_ll + proposed_log_prior + proposed_log_jacobian)
                                  - (current_ll + current_log_prior + current_log_jacobian);

                    let acc = super::mh_accept(log_alpha, rng.uniform().ln());
                    (acc, proposed_ll, proposed_log_prior, proposed_log_jacobian)
                }
            }
        };

        // Robbins–Monro update of the global proposal scale from this
        // accept/reject outcome. Runs from the first warm-up step (independent
        // of `adapt_start`) so it can shrink an over-large initial scale before
        // the covariance shape adaptation begins, and stops at `adapt_stop`.
        if adapting {
            if let Some(ref mut ap) = adaptive {
                adapt_steps += 1;
                ap.adapt_scale(accepted, step);
                if ap.at_scale_floor() {
                    steps_at_scale_floor += 1;
                }
            }
        }

        if accepted {
            if plan.has_joint_blocks() {
                plan.check_round_trip(&proposed_transformed, &proposed_params)
                    .map_err(SimError::Validation)?;
            }
            current_params.copy_from_slice(&proposed_params);
            current_transformed.copy_from_slice(&proposed_transformed);
            current_ll = proposed_ll;
            current_log_prior = proposed_log_prior;
            current_log_jacobian = proposed_log_jacobian;
            n_accepted += 1;
            // Post-burn-in acceptances are counted separately so the
            // reported acceptance_rate excludes the warm-up phase.
            if step >= config.burn_in {
                n_accepted_post_burn += 1;
            }

            let log_posterior = current_ll + current_log_prior;
            if log_posterior > map_log_posterior {
                map_log_posterior = log_posterior;
                map_params.copy_from_slice(&current_params);
                map_loglik = current_ll;
            }
        }

        // Update the Haario statistics with the current position, after
        // rejected steps as well as accepted ones, as in the Haario algorithm. Warm-up only: past `adapt_stop` the
        // shape term is frozen alongside λ, so the kept draws come from one
        // kernel rather than from a proposal that is still moving under them.
        if adapting {
            if let Some(ref mut ap) = adaptive {
                ap.update(&current_transformed);
            }
        }

        // Record step (respecting burn-in and thinning)
        if step >= config.burn_in && (step - config.burn_in).is_multiple_of(config.thin) {
            steps.push(PMMHStep {
                step,
                params: current_params.clone(),
                log_likelihood: current_ll,
                log_prior: current_log_prior,
                accepted,
            });
        }

        if let Some(cb) = on_step {
            cb(step, current_ll, accepted, &current_params);
        }
    }

    // The scale the kept draws were proposed under. What it says about the
    // run (a floor reached, a scale far from its optimum) is judged by the
    // caller from this and `steps_at_scale_floor` (`DiagnosticKind::
    // ScaleAtFloor`, `ScaleFarFromOptimum`); the library reports nothing.
    let final_scale = adaptive.as_ref().map_or(1.0, |ap| ap.scale());

    // acceptance_rate divides by the post-burn-in step count, so it reports
    // the rate over the sampling phase, as Stan reports post-warm-up
    // acceptance. On a resumed chain both counts cover the whole chain: the
    // numerator starts from the resumed run's post-burn-in accepts, as the
    // denominator counts its post-burn-in steps.
    let post_burn_steps = config.n_steps.saturating_sub(config.burn_in);
    let acceptance_rate = if post_burn_steps > 0 {
        n_accepted_post_burn as f64 / post_burn_steps as f64
    } else {
        0.0
    };

    let resume_state = PMMHResumeState {
        config_hash,
        plan_fingerprint: current_fingerprint,
        completed_steps: config.n_steps,
        params: current_params.clone(),
        transformed: current_transformed,
        param_names: plan.active_names(),
        current_ll,
        current_log_prior,
        n_accepted,
        n_accepted_post_burn,
        n_out_of_box_rejections,
        adaptive,
        map_params: map_params.clone(),
        map_loglik,
        map_log_posterior,
    };

    // The recorded `map_loglik` is the single likelihood estimate at the
    // accepted MAP θ. For a particle-filter likelihood that estimate is the
    // maximum over many noisy per-step estimates, so it is biased upward, and
    // the bias grows with better mixing (more distinct θ visited → a higher max
    // of noisy draws ≈ σ·√(2 ln n) above the truth). The result reports a
    // re-evaluation at the MAP θ instead: the mean of a few independent
    // estimates. A deterministic (ODE) likelihood is exact in one eval, so its
    // mean reproduces the recorded value; only a stochastic (PF) likelihood is
    // corrected. The reported best loglik is then an estimate of L(θ̂) that
    // does not depend on how well the chain mixed. The resume state keeps the
    // recorded value, so its MAP tracking stays on the scale it was
    // accumulated on.
    const MAP_REEVAL_REPS: usize = 8;
    let honest_map_loglik = {
        let mut samples = Vec::with_capacity(MAP_REEVAL_REPS);
        for r in 0..MAP_REEVAL_REPS {
            if let Ok(ll) = eval_loglik(&map_params, seed.wrapping_add(0x5347_0000 + r as u64)) {
                if ll.is_finite() {
                    samples.push(ll);
                }
            }
        }
        if samples.is_empty() {
            map_loglik // every re-eval failed (ruled-out θ): keep the recorded value
        } else {
            samples.iter().sum::<f64>() / samples.len() as f64
        }
    };
    // Keep posterior = loglik + prior consistent (the prior part is unchanged).
    let honest_map_log_posterior = honest_map_loglik + (map_log_posterior - map_loglik);

    Ok(PMMHResult {
        steps_at_scale_floor,
        final_scale,
        warmup_steps: adapt_steps,
        target_accept: target_acceptance(d),
        n_out_of_box_rejections,
        steps,
        acceptance_rate,
        n_steps: config.n_steps,
        map_params,
        map_loglik: honest_map_loglik,
        map_log_posterior: honest_map_log_posterior,
        resume_state,
    })
}

// ── MCMC diagnostics ───────────────────────────────────────────────

/// Effective sample size of one chain: the number of independent draws that
/// would estimate the chain's mean as precisely as its `n` correlated draws
/// do, `n / τ̂`, where `τ̂` estimates the integrated autocorrelation time
/// `τ = 1 + 2·Σ_{t≥1} ρ_t` and `ρ_t` is the lag-`t` autocorrelation.
///
/// The value is the one the R package `posterior` (1.7.0) returns from
/// `ess_basic(x, split = FALSE)` for a single chain, computed by the routine
/// the bulk and tail effective sample sizes use (`ess` in
/// `inference/convergence.rs`) on the raw draws, with no splitting and no
/// rank normalization. `tests/mcmc_ess_oracle.rs` compares the two on
/// committed draws. The steps, and where each comes from:
///
/// * **Autocorrelation.** `ρ̂_t = γ̂_t / γ̂_0 − 1/(n − 1)`, with `γ̂_t` the
///   autocovariance normalized by `n`, not `n − t`; `posterior` and Stan
///   use that normalization and cite Geyer (1992) for it. The `1/(n − 1)`
///   term is what their multi-chain formula `1 − (W − γ̂_t) / var⁺` reduces
///   to for one chain.
/// * **Pairing.** Geyer's pair sums are `Γ̂_m = ρ̂_{2m} + ρ̂_{2m+1}` for
///   `m = 0, 1, …`, so the first pair is `ρ̂_0 + ρ̂_1` with `ρ̂_0 = 1`
///   (Geyer 2011, _Handbook of Markov Chain Monte Carlo_ §1.10.2, eq. 1.18,
///   citing Theorem 3.1 of Geyer 1992, "Practical Markov chain Monte
///   Carlo", _Statistical Science_ 7(4):473-511). The sum stops at the
///   first non-positive pair, or when the lag reaches `n − 5`: the initial
///   positive sequence.
/// * **Monotone correction.** A pair sum larger than the one before it is
///   replaced by that earlier sum: Geyer's initial monotone sequence, the
///   criterion the Stan Reference Manual (2.40, "Effective sample size",
///   "Estimation of effective sample size") names.
/// * **Estimate.** Let `Γ̂_k` be the pair at which the sum stopped. For
///   `k ≥ 1`, `τ̂ = −1 + 2·Σ_{m<k} Γ̂_m + ρ̂_{2k}`, the last term added only
///   when positive. `posterior` and Stan (`stan::analyze::ess`) add that term
///   to reduce the estimator's variance for negatively autocorrelated chains.
///   For `k = 0` (the first pair is non-positive, or the chain has five or
///   fewer draws, for which the lag limit stops the sum before its first
///   step) `ρ̂_0` stays in the sum, as it does in `posterior`:
///   `τ̂ = −1 + 2·ρ̂_0 + ρ̂_0 = 2`, whatever the draws are.
/// * **Upper bound.** `τ̂` is not allowed below `1 / log10(n)`, so the result
///   is at most `n·log10(n)`. `posterior` and Stan apply the same bound. A
///   negatively autocorrelated chain has `τ < 1` and an effective sample
///   size above `n`, which is reported up to that bound.
///
/// Geyer's results assume a reversible chain. The estimate uses one chain's
/// own variance, so it cannot show that chains disagree with one another;
/// [`super::convergence::rank_convergence`] does that.
///
/// A chain of three to five draws therefore has a value that does not depend
/// on its draws: `n/2` for four and five, and the upper bound
/// `3·log10(3) ≈ 1.43` for three, where the bound is below `3/2`.
///
/// `posterior` returns `NA` for a constant chain and for fewer than three
/// draws. Here a chain with no variance is 1 effective draw, fewer than three
/// draws are worth their count, and the result is never below 1 for a
/// non-empty chain.
pub fn mcmc_ess(chain: &[f64]) -> f64 {
    let n = chain.len();
    if n < 3 { return n as f64; }

    let mean = chain.iter().sum::<f64>() / n as f64;
    let var = chain.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    if var < 1e-30 { return 1.0; }

    // `f64::max` returns the other operand for a `NaN`, which the shared
    // routine gives for a chain it counts as constant or one with a
    // non-finite draw.
    super::convergence::ess(&[chain.to_vec()]).max(1.0)
}

#[cfg(test)]
mod adaptive_scale_bound_tests {
    use super::{
        scale_is_far_from_optimum, AdaptiveProposal, LOG_SCALE_MIN, SCALE_DEVIATION_FACTOR,
    };

    /// The end-of-run report flags a departure from λ = 1 in either direction,
    /// at the factor the constant names and not before. The band has to admit
    /// the ordinary case (an adaptation that settles at 1.5 is doing its job)
    /// while catching a chain that sampled at 1e-4, which the `LOG_SCALE_MIN`
    /// floor warning cannot see because it never reaches the floor.
    #[test]
    fn the_scale_report_flags_departures_beyond_the_named_factor() {
        assert!(!scale_is_far_from_optimum(1.0), "λ = 1 is the optimum");
        assert!(!scale_is_far_from_optimum(1.5));
        assert!(!scale_is_far_from_optimum(0.5));
        // The band is closed at the factor itself.
        assert!(!scale_is_far_from_optimum(SCALE_DEVIATION_FACTOR));
        assert!(!scale_is_far_from_optimum(1.0 / SCALE_DEVIATION_FACTOR));
        assert!(scale_is_far_from_optimum(SCALE_DEVIATION_FACTOR * 1.01));
        assert!(scale_is_far_from_optimum(1.0 / (SCALE_DEVIATION_FACTOR * 1.01)));
        // A chain that ended ~2,000× narrower than its own covariance
        // estimate, and one pinned to the floor.
        assert!(scale_is_far_from_optimum(4.788e-4));
        assert!(scale_is_far_from_optimum(LOG_SCALE_MIN.exp()));
        // A scale that is not a number is not a scale near 1.
        assert!(scale_is_far_from_optimum(f64::NAN));
    }

    /// The Robbins–Monro scalar λ multiplies the Haario shape term (`run_pmmh`,
    /// the `*dz *= lambda` loop). Haario et al.'s `εI` floors the *shape*
    /// term's SD at 1e-3, but λ multiplies that term, so an unbounded λ would
    /// void the only floor the composite proposal has, and a pseudo-marginal
    /// chain drives λ down without bound, because the target acceptance it is
    /// chasing is unattainable and the recursion therefore has no root.
    ///
    /// The projection onto `[LOG_SCALE_MIN, LOG_SCALE_MAX]` gives that floor.
    #[test]
    fn robbins_monro_scale_stops_at_its_lower_bound() {
        let mut ap = AdaptiveProposal::new(6);
        // A chain whose attainable acceptance sits below the target: 15% here,
        // versus target 0.234 + 0.206/6 = 0.2683. With no bound, log λ drifts
        // as −(a* − a)·T^0.4/0.4 and never settles.
        for step in 0..200_000 {
            ap.adapt_scale(step % 20 < 3, step); // exactly 15%
        }
        println!("lambda after 200k steps at 15% acceptance = {:.3e}", ap.scale());
        assert!(
            (ap.scale() - LOG_SCALE_MIN.exp()).abs() < 1e-12,
            "lambda must come to rest exactly on the bound, got {:.3e} against \
             a bound of {:.3e}",
            ap.scale(),
            LOG_SCALE_MIN.exp(),
        );
        assert!(
            ap.at_scale_floor(),
            "a chain pinned at the bound must report itself at the floor, so \
             the run can be flagged as one that did not explore",
        );
    }

    /// The bound must not bind on a chain that can reach its target. An exact
    /// likelihood at the optimal acceptance leaves λ near 1, far clear of the
    /// floor: the deterministic `mh` sampler's regime, which the bound must
    /// not perturb.
    #[test]
    fn a_chain_meeting_its_target_never_reaches_the_bound() {
        let mut ap = AdaptiveProposal::new(6);
        let target = ap.target_accept();
        // Accept at exactly the target rate, spread evenly (Bresenham). Evenly
        // matters: γ_t decreases within any repeating block, so a pattern that
        // clusters acceptances early in each block weights them by a larger γ
        // and drifts λ upward even at the right average rate.
        let accepts_at = |step: usize| {
            ((step + 1) as f64 * target).floor() > (step as f64 * target).floor()
        };
        for step in 0..200_000 {
            ap.adapt_scale(accepts_at(step), step);
        }
        println!(
            "lambda after 200k steps at 27% acceptance (target {target:.4}) = {:.3e}",
            ap.scale()
        );
        assert!(
            !ap.at_scale_floor(),
            "a chain accepting at its target must not be reported at the floor",
        );
        assert!(
            ap.scale() > 0.1 && ap.scale() < 10.0,
            "lambda should stay near 1 for a chain at its target, got {:.3e}",
            ap.scale(),
        );
    }
}
