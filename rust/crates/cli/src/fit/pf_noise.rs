//! Likelihood-noise preflight for the pseudo-marginal samplers: what the
//! particle filter's log-likelihood spread is, and what acceptance rate that
//! spread allows the proposal adaptation to reach. The measurement is stored
//! with the method's artifact ([`PfNoiseCheck`]) as well as printed.
//!
//! # The quantities
//!
//! - `sigma` — the standard deviation of one estimated log-likelihood
//!   `log L̂` at a fixed parameter vector. It scales as `1/sqrt(N)` in the
//!   particle count, which is why a spread reported without its particle
//!   count is not a number anyone can act on.
//! - `s` — the standard deviation of the *difference*
//!   `log L̂(θ') − log L̂(θ)`. This is what enters the Metropolis ratio, so it
//!   is what governs acceptance. For two independent evaluations at the *same*
//!   noise level `s = sigma·sqrt(2)`. That identity is not assumed here — `s`
//!   is measured.
//! - `d` — the number of estimated parameters.
//!
//! `s` is generally not `sigma·sqrt(2)` even for plain PMMH, which can look
//! like a defect. The two evaluations of a pair sit at different θ, and the
//! filter's noise level varies across the parameter space: for independent
//! evaluations `s = sqrt(sigma_θ² + sigma_θ'²)`. The initial proposal can be
//! a large move, and the filter can be much noisier where it lands than at
//! the base θ.
//!
//! It follows that what the preflight reports is a *bound* on the ceiling, not
//! the ceiling. `2·Φ(−s/2)` is derived at `λ → 0`, where both evaluations sit
//! at θ and the spread is `sigma_θ·sqrt(2)`. A full-size step gives a larger
//! `s` whenever the filter is noisier at θ', so the reported number lands below
//! the true `λ → 0` ceiling and the check can warn where a root does exist —
//! a false alarm, which is why the disposition is warn-and-proceed rather than
//! refuse. The direction is the usual one and not a guarantee: a θ' that lands
//! somewhere quieter than the checked point pushes the reported number above the
//! limit instead. [`report`] says this in the output rather than leaving the
//! number to read as the limit itself.
//!
//! # The check
//!
//! In the small-step limit a pseudo-marginal random-walk Metropolis accepts at
//! most `2·Φ(−s/2)`: a vanishing step cannot beat a current state whose
//! likelihood estimate came out high by chance. The Robbins–Monro scale
//! adaptation drives toward `0.234 + 0.206/d`, the optimal-scaling target for
//! an *exact* likelihood. When the ceiling sits below that target the
//! recursion has no root, and `log λ` falls for as long as the chain stays
//! where the filter is that noisy. The noise varies with θ, so a chain that
//! moves somewhere quieter can find a root again.
//!
//! So the preflight computes both numbers and says which side of the ceiling
//! the run sits on. It does not compare `sigma` against a hand-tuned band.
//!
//! # Three constraints on the measurement
//!
//! 1. **`s` is measured, never derived from `sigma`.** `s = sigma·sqrt(2)`
//!    holds only where the filter is equally noisy at θ and θ', which in
//!    general it is not. [`measure`] therefore evaluates each pair and takes
//!    `sd(difference)` directly.
//! 2. **The ceiling assumes `log L̂` is approximately Gaussian, and the error
//!    is one-sided.** Under skew the predicted ceiling is *optimistic*, which
//!    is the wrong direction for a check whose job is to catch collapse. The
//!    approximation tightens as the noise becomes a sum over more observation
//!    times (`GAUSSIAN_OBS_FLOOR`), so [`report`] states the assumption
//!    alongside the observation count instead of presenting the ceiling as
//!    unconditional.
//! 3. **A base-point measurement is a best case.** The filter's noise level
//!    varies across the parameter space, so the second evaluation of each pair
//!    is taken at a `θ'` drawn from the initial proposal rather than at `θ`
//!    (see [`draw_proposed_theta`]).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use sim::rng::StatefulRng;

use super::layout::EstimatedSpec;
use super::runner::{self, FitRunConfig};

/// Evaluation pairs the preflight measures.
///
/// A spread of differences needs pairs, so this is `2 × NOISE_PAIRS` filter
/// evaluations. Twenty puts the standard error of `s` at
/// `1/sqrt(2·19) ≈ 16%`, and fewer pairs trades directly against that.
pub const NOISE_PAIRS: usize = 20;

/// Observation times above which `2·Φ(−s/2)`'s Gaussian assumption is tight.
///
/// The estimator's log-likelihood is a sum of per-window increments, so it
/// approaches normality in the number of observation times. Measured relative
/// error of the ceiling under a realistic skewed estimator: 54% at 1
/// observation, 9% at 5, under 1% at 20. Below this the
/// ceiling is reported as an upper bound rather than an estimate.
const GAUSSIAN_OBS_FLOOR: usize = 20;

/// Stream offset for the `θ'` draw, so the parameter perturbation cannot
/// collide with any particle-filter seed derived from the same method seed.
const THETA_PRIME_STREAM: u64 = 0x9E37_79B9_7F4A_7C15;

/// Seed for the pre-run likelihood-noise check, derived from the fit's seed
/// with a dedicated domain tag so it never coincides with any chain's seed
/// (`crate::util::derive_chain_seed(fit_seed, chain_id)`).
pub fn preflight_seed(fit_seed: u64) -> u64 {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"camdl/pmmh/preflight-noise-check/v1");
    h.update(fit_seed.to_le_bytes());
    let digest = h.finalize();
    u64::from_le_bytes(digest[..8].try_into().unwrap())
}

/// The measured likelihood noise for one pseudo-marginal method, persisted with
/// the method artifact.
///
/// Everything here is needed to read `sigma` and `s`: the particle count
/// because `sigma ∝ 1/sqrt(N)`, and the pair count because it sets the
/// standard error of both spreads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PfNoiseCheck {
    /// Standard deviation of a single `log L̂` at the checked θ.
    pub sigma: f64,
    /// Standard deviation of `log L̂(θ') − log L̂(θ)` over independent
    /// evaluations.
    pub s: f64,
    /// Particles each evaluation used. `sigma` is meaningless without it.
    pub n_particles: usize,
    /// Evaluation pairs behind both spreads.
    pub pairs: usize,
    /// Mean of the `log L̂` evaluations at the checked θ — the `log L̂ mean` the
    /// check prints. NaN in a `fit_state.toml` written before it was recorded,
    /// so an old record cannot show a mean it never had.
    #[serde(default = "f64_nan")]
    pub ll_mean: f64,
    /// The estimated parameter vector at which the pre-run check evaluated
    /// (chain 0's first start passing `check_params`). Empty in records
    /// written before this field existed.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub theta: BTreeMap<String, f64>,
}

fn f64_nan() -> f64 {
    f64::NAN
}

impl PfNoiseCheck {
    /// `2·Φ(−s/2)` — the acceptance rate this spread allows.
    pub fn ceiling(&self) -> f64 {
        acceptance_ceiling(self.s)
    }

    /// One standard error on `s`.
    pub fn s_standard_error(&self) -> f64 {
        spread_standard_error(self.s, self.pairs)
    }
}

/// The acceptance rate a pseudo-marginal random-walk Metropolis tends to as
/// the proposal scale goes to zero: `2·Φ(−s/2)`.
///
/// Equivalently `2·Φ(−sigma/sqrt(2))` in that limit, where both evaluations see
/// the same noise level; the `s` form is the one implemented against because it
/// is scheme-agnostic.
///
/// Exact in its argument. What makes the *reported* figure a bound rather than
/// the limit is which `s` [`measure`] feeds it — one taken across a full
/// proposal step. See the module docs.
pub fn acceptance_ceiling(s: f64) -> f64 {
    if !s.is_finite() || s < 0.0 {
        return f64::NAN;
    }
    2.0 * sim::inference::normal_cdf(-s / 2.0)
}

/// The target the Robbins–Monro scale adaptation drives toward:
/// `0.234 + 0.206/d`.
///
/// The sampler's own formula (`sim::inference::pmmh::target_acceptance`), so
/// the preflight cannot report a ceiling against a target the sampler does not
/// use.
pub fn target_acceptance(d: usize) -> f64 {
    sim::inference::pmmh::target_acceptance(d)
}

/// The spread at which the ceiling equals the target — above it the
/// Robbins–Monro recursion has no root.
///
/// Solved in closed form from [`acceptance_ceiling`]: `2·Φ(−s/2) = a*` gives
/// `s = −2·Φ⁻¹(a*/2)`. Dividing by `sqrt(2)` gives the `sigma` crossovers
/// (1.565 at `d = 6`, 1.640 at `d = 17`, asymptotically 1.683).
pub fn crossover_s(d: usize) -> f64 {
    -2.0 * sim::inference::normal_quantile(target_acceptance(d) / 2.0)
}

/// One standard error of a standard deviation estimated from `n` values:
/// `s/sqrt(2(n−1))`.
///
/// The large-sample normal result. At the [`NOISE_PAIRS`] pairs this preflight
/// takes that is 16% of `s` — one standard error, roughly 68% coverage, not a confidence
/// interval.
pub fn spread_standard_error(s: f64, n: usize) -> f64 {
    if n < 2 {
        return f64::NAN;
    }
    s / (2.0 * (n - 1) as f64).sqrt()
}

/// Which side of the acceptance ceiling this run sits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CeilingVerdict {
    /// The ceiling is above the target: a proposal scale achieving the target
    /// exists, so the adaptation has a root to converge to.
    Reachable,
    /// The ceiling is below the target: no proposal scale reaches it, so
    /// `log λ` falls for the whole run.
    Unreachable,
    /// The interval on `s` straddles the crossover, so the measurement does
    /// not separate the two.
    Unresolved,
}

/// Classify `s` against the crossover, refusing to pick a side when one
/// standard error covers it.
///
/// The band is one standard error rather than the wider 95% read that
/// [`report`] also prints: at [`NOISE_PAIRS`] pairs a two-standard-error band is ±32% of
/// `s`, which would return `Unresolved` for most realistic fits and say
/// nothing. One standard error asserts a side only when the measurement is at
/// least that far from the crossover, and the printed 95% half-width lets a
/// reader see how much wider the honest interval is.
pub fn ceiling_verdict(s: f64, se: f64, d: usize) -> CeilingVerdict {
    let cross = crossover_s(d);
    if s + se < cross {
        CeilingVerdict::Reachable
    } else if s - se > cross {
        CeilingVerdict::Unreachable
    } else {
        CeilingVerdict::Unresolved
    }
}

/// Reduce paired evaluations to the two spreads.
///
/// `None` when there are fewer than two pairs or any evaluation is
/// non-finite: a θ the filter rules out (`−∞`) has no spread, and reporting a
/// `NaN` as a measurement would be worse than reporting nothing.
pub fn summarize(
    base_lls: &[f64],
    proposed_lls: &[f64],
    n_particles: usize,
) -> Option<PfNoiseCheck> {
    let n = base_lls.len();
    if n < 2 || proposed_lls.len() != n {
        return None;
    }
    if base_lls.iter().chain(proposed_lls).any(|l| !l.is_finite()) {
        return None;
    }
    let diffs: Vec<f64> = base_lls.iter().zip(proposed_lls)
        .map(|(&b, &p)| p - b)
        .collect();
    Some(PfNoiseCheck {
        sigma: sample_sd(base_lls),
        s: sample_sd(&diffs),
        n_particles,
        pairs: n,
        ll_mean: base_lls.iter().sum::<f64>() / n as f64,
        theta: BTreeMap::new(),
    })
}

/// Sample standard deviation, `n − 1` in the denominator.
fn sample_sd(xs: &[f64]) -> f64 {
    let n = xs.len();
    debug_assert!(n >= 2, "sample_sd needs at least two values");
    let mean = xs.iter().sum::<f64>() / n as f64;
    (xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt()
}

/// Draw the `θ'` the second evaluation of every pair is taken at.
///
/// This is the chain's own first move: on the transformed scale the step-0
/// proposal is `z' = z + proposal_sd·N(0,1)`, with the Robbins–Monro scale at
/// its starting value `λ = 1` and the Haario shape term not yet learned.
///
/// **One `θ'`, reused across every pair, on purpose.** The pair difference is
/// `log L̂(θ') − log L̂(θ)`; with `θ'` held fixed the true log-likelihood
/// difference is a constant offset, so the spread of the differences is the
/// estimator noise alone — which is the quantity the ceiling is a function of.
/// Redrawing `θ'` per pair would fold the curvature of the log-likelihood
/// surface between θ and its neighbours into `s` and overstate it, and the
/// ceiling would then be a statement about the posterior rather than about the
/// filter. The cost is that the measurement is conditional on the one `θ'`
/// drawn, which is why the seed is deterministic and the pair count is
/// persisted.
pub fn draw_proposed_theta(
    base: &[f64],
    specs: &[EstimatedSpec],
    proposal_sd: &[f64],
    seed: u64,
) -> Vec<f64> {
    let mut rng = StatefulRng::new(seed ^ THETA_PRIME_STREAM);
    let mut theta = base.to_vec();
    for (i, spec) in specs.iter().enumerate() {
        let z = spec.to_transformed(base[spec.index]);
        let step = proposal_sd.get(i).copied().unwrap_or(0.0);
        theta[spec.index] = spec.from_transformed(z + step * rng.normal());
    }
    theta
}

/// Plan-aware version of [`draw_proposed_theta`]: bit-identical to
/// [`draw_proposed_theta`] for scalar plans, and proposes in active coordinate
/// `z` space when joint reparameterization maps are selected. Returns `Err`
/// on a map fault or if no in-box proposal can be drawn at the initial scales
/// (never silently falling back to the unmoved checked point).
pub fn draw_proposed_theta_with_plan(
    base: &[f64],
    specs: &[EstimatedSpec],
    plan: &sim::inference::parameter_plan::ParameterPlan,
    proposal_sd: &[f64],
    seed: u64,
) -> Result<Vec<f64>, String> {
    if !plan.has_joint_blocks() {
        return Ok(draw_proposed_theta(base, specs, proposal_sd, seed));
    }
    let z0 = plan.try_encode(base)?;
    let mut rng = StatefulRng::new(seed ^ THETA_PRIME_STREAM);
    let mut theta = base.to_vec();
    for _ in 0..128 {
        let z_prop: Vec<f64> = z0
            .iter()
            .enumerate()
            .map(|(i, &z)| z + proposal_sd.get(i).copied().unwrap_or(0.0) * rng.normal())
            .collect();
        theta.copy_from_slice(base);
        match plan.decode_checked(&z_prop, &mut theta)? {
            sim::inference::parameter_plan::DecodeOutcome::Valid(_) => return Ok(theta),
            sim::inference::parameter_plan::DecodeOutcome::OutOfBox { .. }
            | sim::inference::parameter_plan::DecodeOutcome::CoordinateOverflow => {}
        }
    }
    Err(
        "pmmh: could not draw an in-box proposal θ' for the PF-noise preflight in 128 attempts; \
         reduce initial [method.proposal] step sizes or widen target boxes"
            .to_string(),
    )
}

/// Evaluate `NOISE_PAIRS` pairs of `log L̂`, under the scheme this method runs.
///
/// Returns `(base_lls, proposed_lls)`, parallel and in pair order. Errors are
/// the inference convention: a structural error surfaces, a ruled-out θ is
/// `Ok(−∞)` (which [`summarize`] then declines to turn into a spread).
///
/// Two independent bootstrap filters per pair, so `s² = sigma_θ² + sigma_θ'²`
/// — equal to `2·sigma²` only where the filter is equally noisy at both θ.
pub fn measure(
    config: &FitRunConfig,
    base: &[f64],
    proposed: &[f64],
    n_particles: usize,
    pairs: usize,
    seed: u64,
) -> Result<(Vec<f64>, Vec<f64>), sim::error::SimError> {
    // Base-θ seeds are `seed + i`, and the mean of these evaluations is the
    // method's `initial_loglik`. The θ' evaluations take the block above.
    let base_lls = (0..pairs)
        .map(|i| runner::run_quick_pfilter(config, base, n_particles, seed.wrapping_add(i as u64)))
        .collect::<Result<Vec<f64>, _>>()?;
    let proposed_lls = (0..pairs)
        .map(|i| runner::run_quick_pfilter(
            config, proposed, n_particles, seed.wrapping_add((pairs + i) as u64)))
        .collect::<Result<Vec<f64>, _>>()?;
    Ok((base_lls, proposed_lls))
}

/// Render the preflight report.
///
/// Split from the printing so the verdict and its wording are testable without
/// capturing stderr, as `preflight_specs` in `runner.rs` is. `n_obs` is the
/// number of observation times the log-likelihood sums over, which is what
/// decides whether the Gaussian assumption behind the ceiling is tight.
pub fn report(check: &PfNoiseCheck, d: usize, n_obs: usize) -> String {
    let se = check.s_standard_error();
    let ceiling = check.ceiling();
    let target = target_acceptance(d);
    let cross = crossover_s(d);
    let verdict = ceiling_verdict(check.s, se, d);

    let mut out = String::new();
    out.push_str(&format!(
        "  log L̂ mean = {:.1}, sd σ = {:.2} ({} particles, {} pairs)\n",
        check.ll_mean, check.sigma, check.n_particles, check.pairs));
    out.push_str(&format!(
        "  log L̂ ratio spread s = {:.2} ±{:.2} (1 SE, ~68%; ±{:.2} for a 95% read)\n",
        check.s, se, 2.0 * se));
    out.push_str(
        "    at base θ against one θ' from the initial proposal, independent evaluations\n");
    out.push_str(&format!(
        "  acceptance ceiling 2·Φ(-s/2) = {}   target 0.234 + 0.206/d = {:.1}% (d = {})\n",
        percent(ceiling), target * 100.0, d));
    out.push_str(
        "    s spans a full proposal step, not the λ→0 limit the formula derives, and \
         the\n    filter is usually noisier at θ' than at θ — so read the ceiling as a \
         conservative\n    bound on that limit rather than as the limit itself.\n");

    match verdict {
        CeilingVerdict::Unreachable => {
            out.push_str(&format!(
                "  {tag} — at this point the filter noise caps \
                 acceptance below {:.1}%,\n    \
                 so no proposal scale reaches it; s would have to fall below {:.2} to \
                 clear the target.\n    \
                 If the chains stay where the filter is this noisy, the Robbins-Monro \
                 adaptation\n    \
                 shrinks λ and they under-mix. The noise varies with θ, so chains that \
                 move can\n    \
                 settle at the target: check acceptance after warm-up.\n    {}\n    \
                 Proceeding anyway — a diagnosis, not a refusal, and a conservative \
                 one: a\n    bound below the limit can warn where a root does exist.\n",
                target * 100.0, cross, REMEDY,
                tag = crate::out::paint::stderr().paint("⚠ ceiling below target", crate::out::paint::Style::Warn)));
        }
        CeilingVerdict::Reachable => {
            out.push_str(&format!(
                "  {tag} — a proposal scale reaching {:.1}% \
                 exists (s would have to\n    exceed {:.2} for it not to).\n",
                target * 100.0, cross,
                tag = crate::out::paint::stderr().paint("✓ ceiling above target", crate::out::paint::Style::Ok)));
            out.push_str(&halving_hint(check, se, cross));
            out.push_str(&gaussian_caveat(n_obs));
        }
        CeilingVerdict::Unresolved => {
            out.push_str(&format!(
                "  {tag} — s = {:.2} ± {:.2} (1 SE) straddles \
                 the crossover s* = {:.2},\n    \
                 where the ceiling equals the target. {} pairs cannot separate the two; \
                 more pairs\n    narrow the interval, more particles move s itself.\n",
                check.s, se, cross, check.pairs,
                tag = crate::out::paint::stderr().paint("? verdict unresolved", crate::out::paint::Style::Warn)));
            out.push_str(&gaussian_caveat(n_obs));
        }
    }
    out
}

/// Format an acceptance rate, without letting rounding read as exactly zero.
///
/// At `s = 9.4` the ceiling is 3e-6, and `0.0%` invites the reader to take it
/// for a formatting artifact rather than the statement it is: this chain
/// essentially cannot accept a small move.
fn percent(p: f64) -> String {
    if p > 0.0 && p < 0.0005 {
        "<0.1%".to_string()
    } else {
        format!("{:.1}%", p * 100.0)
    }
}

/// What moves `s` at the start point, and the other cause the check cannot
/// tell apart from noise.
///
/// A longer chain is not on the list: the ceiling is a property of the
/// estimator, so more steps at the same noise level buy nothing. Particles are
/// one remedy, not the only one: chains that start where the model fits badly
/// see a noisier filter there, and are moved by their starts or the prior they
/// are drawn from.
const REMEDY: &str = "Raise particles (σ ∝ 1/√N) if acceptance stays low, which is one \
                      remedy;\n    at this noise a longer chain does not help. Chains \
                      started in a low-likelihood\n    region may need other starts or \
                      another prior instead.";

/// Whether the run is buying precision the acceptance ceiling does not need.
///
/// Derived rather than banded: for independent evaluations `s = sigma·sqrt(2)`
/// and `sigma ∝ 1/sqrt(N)`, so halving the particle count multiplies `s` by
/// exactly `sqrt(2)`, and the hint fires only when the ceiling would still
/// clear the target there, so the advice follows from the target rather than
/// from a fixed band on `sigma`.
fn halving_hint(check: &PfNoiseCheck, se: f64, cross: f64) -> String {
    let s_halved = check.s * std::f64::consts::SQRT_2;
    if s_halved + se * std::f64::consts::SQRT_2 >= cross {
        return String::new();
    }
    format!(
        "    Halving particles to {} would put s at {:.2} (s ∝ 1/√N for independent\n             evaluations), still clear of the crossover — the run is paying for precision\n             the acceptance rate does not need.\n",
        check.n_particles / 2, s_halved)
}

/// The one-sided assumption behind the ceiling, stated where it can mislead.
///
/// Skew in `log L̂` makes `2·Φ(−s/2)` read *high*, so it is the verdicts that
/// clear or nearly clear the target that need the caveat; a run already told
/// its ceiling is below the target is, if anything, in worse shape than the
/// number says.
fn gaussian_caveat(n_obs: usize) -> String {
    if n_obs >= GAUSSIAN_OBS_FLOOR {
        format!(
            "    2·Φ(-s/2) assumes log L̂ is approximately Gaussian; summed over {} \
             observation\n    times that holds to about 1%.\n",
            n_obs)
    } else {
        format!(
            "    2·Φ(-s/2) assumes log L̂ is approximately Gaussian, and this fit sums \
             over only\n    {} observation times. Under skew the formula reads high, so \
             treat the ceiling as\n    an upper bound.\n",
            n_obs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ceiling formula is checkable in closed form. These are the values
    /// the proposal tabulates and that its Monte Carlo of the noise-only chain
    /// reproduces, so they pin the formula rather than restating it.
    #[test]
    fn ceiling_matches_the_closed_form_values() {
        // σ = 1 → s = √2; the proposal's Monte Carlo gives 0.4805 / 0.4807.
        assert!((acceptance_ceiling(std::f64::consts::SQRT_2) - 0.479500).abs() < 1e-5,
            "σ = 1: got {}", acceptance_ceiling(std::f64::consts::SQRT_2));
        // σ = 2 → 15.73%, the number in the proposal's "Mechanism" table.
        assert!((acceptance_ceiling(2.0 * std::f64::consts::SQRT_2) - 0.157299).abs() < 1e-5,
            "σ = 2: got {}", acceptance_ceiling(2.0 * std::f64::consts::SQRT_2));
        // σ = 1.812, Sherlock et al.'s optimal noise level → 20.01%.
        assert!((acceptance_ceiling(1.812 * std::f64::consts::SQRT_2) - 0.200089).abs() < 1e-5,
            "σ = 1.812: got {}", acceptance_ceiling(1.812 * std::f64::consts::SQRT_2));
        // A noise-free likelihood accepts without a ceiling.
        assert!((acceptance_ceiling(0.0) - 1.0).abs() < 1e-12);
    }

    /// The crossovers the proposal tabulates, in σ. `crossover_s` works in `s`
    /// because the ceiling does; `s/√2` is the σ the table reports.
    #[test]
    fn crossover_matches_the_proposal_table() {
        for (d, sigma_star) in [(1usize, 1.09), (6, 1.565), (17, 1.640), (50, 1.67)] {
            let got = crossover_s(d) / std::f64::consts::SQRT_2;
            assert!((got - sigma_star).abs() < 5e-3,
                "d = {d}: crossover σ {got:.4}, proposal table {sigma_star}");
        }
        // It asymptotes to 1.683.
        assert!((crossover_s(1_000_000) / std::f64::consts::SQRT_2 - 1.683).abs() < 1e-3);
    }

    /// `crossover_s` inverts `acceptance_ceiling` at the target, so the two
    /// cannot drift: the verdict compares `s` against the crossover while the
    /// report prints the ceiling, and a mismatch would let them disagree.
    #[test]
    fn crossover_inverts_the_ceiling_at_the_target() {
        for d in [1usize, 2, 6, 17, 50, 200] {
            let at_crossover = acceptance_ceiling(crossover_s(d));
            assert!((at_crossover - target_acceptance(d)).abs() < 1e-8,
                "d = {d}: ceiling at crossover {at_crossover}, target {}",
                target_acceptance(d));
        }
    }

    /// The target must be the one the sampler actually adapts toward
    /// (`AdaptiveProposal::target_accept`), or the report compares a measured
    /// ceiling against a number no code uses.
    #[test]
    fn target_matches_the_samplers_own_target() {
        assert!((target_acceptance(1) - 0.44).abs() < 1e-9);
        assert!((target_acceptance(17) - 0.2461176470588).abs() < 1e-9);
        assert!(target_acceptance(1_000_000) > 0.234);
    }

    /// 20 pairs put one standard error at 16% of `s` — the number the report
    /// prints and the band the verdict uses.
    #[test]
    fn standard_error_is_sixteen_percent_at_twenty_pairs() {
        let se = spread_standard_error(1.0, NOISE_PAIRS);
        assert!((se - 0.16222).abs() < 1e-4, "got {se}");
        // Near the d = 17 crossover of σ = 1.64 that is ±0.26 at 1 SE.
        let s = crossover_s(17);
        let se_at_crossover = spread_standard_error(s, NOISE_PAIRS) / std::f64::consts::SQRT_2;
        assert!((se_at_crossover - 0.266).abs() < 5e-3, "got {se_at_crossover}");
    }

    /// Independent evaluations must give `s = σ·√2`; anything else means the
    /// pairing is wrong. Built from a fixed antisymmetric pattern so the
    /// arithmetic is exact rather than sampled.
    #[test]
    fn independent_pairs_at_equal_noise_give_s_equals_sigma_root_two() {
        let base: Vec<f64> = (0..20).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let proposed: Vec<f64> = (0..20).map(|i| if i % 4 < 2 { 1.0 } else { -1.0 }).collect();
        let c = summarize(&base, &proposed, 1000).expect("finite");
        // The two patterns are orthogonal over their 20 values and have equal
        // spread, so the difference has exactly √2 times the spread of either.
        // (Each is ±1 about a zero mean, so the n−1 sample sd is √(20/19).)
        assert!((c.sigma - (20.0f64 / 19.0).sqrt()).abs() < 1e-12, "σ = {}", c.sigma);
        assert!((c.s - c.sigma * std::f64::consts::SQRT_2).abs() < 1e-12,
            "s = {} should be σ√2 = {}", c.s, c.sigma * std::f64::consts::SQRT_2);
    }

    /// A ruled-out θ has no spread. Reporting `NaN` as a measurement would be
    /// worse than reporting nothing, so `summarize` declines.
    #[test]
    fn a_ruled_out_evaluation_yields_no_measurement() {
        let base = vec![-10.0; 5];
        let mut proposed = vec![-11.0; 5];
        proposed[2] = f64::NEG_INFINITY;
        assert!(summarize(&base, &proposed, 100).is_none());
        assert!(summarize(&base[..1], &proposed[..1], 100).is_none());
    }

    fn check_at(s: f64, sigma: f64) -> PfNoiseCheck {
        PfNoiseCheck { sigma, s, n_particles: 19_200, pairs: NOISE_PAIRS, ll_mean: -100.0, theta: BTreeMap::new() }
    }

    /// The defect this replaces: `σ = 2` printed a green "PF variance OK
    /// (target: 1-3)". It must now name the ceiling, the target, and the side.
    #[test]
    fn a_sigma_of_two_is_reported_as_below_the_target_not_as_ok() {
        let c = check_at(2.0 * std::f64::consts::SQRT_2, 2.0);
        let out = report(&PfNoiseCheck { ll_mean: -1234.5, ..c.clone() }, 17, 84);
        assert!(!out.contains("OK"), "must not bless the run: {out}");
        assert!(out.contains("2·Φ(-s/2) = 15.7%"), "ceiling missing: {out}");
        assert!(out.contains("24.6%"), "target missing: {out}");
        assert!(out.contains("ceiling below target"), "verdict missing: {out}");
        assert!(out.contains("If the chains stay where the filter is this noisy"),
            "consequence missing: {out}");
        assert_eq!(ceiling_verdict(c.s, c.s_standard_error(), 17),
            CeilingVerdict::Unreachable);
    }

    /// A quiet filter clears the target and says so, with the Gaussian
    /// assumption attached — that is the branch skew can mislead.
    #[test]
    fn a_quiet_filter_clears_the_target_and_states_the_assumption() {
        let c = check_at(0.5 * std::f64::consts::SQRT_2, 0.5);
        let out = report(&PfNoiseCheck { ll_mean: -1234.5, ..c.clone() }, 17, 84);
        assert!(out.contains("ceiling above target"), "{out}");
        assert!(out.contains("approximately Gaussian"), "{out}");
        assert!(out.contains("84 observation"), "{out}");
        assert_eq!(ceiling_verdict(c.s, c.s_standard_error(), 17), CeilingVerdict::Reachable);
    }

    /// The particle-count hint the old banded check gave, now derived: it
    /// fires only when halving particles would still clear the crossover.
    #[test]
    fn the_halving_hint_is_derived_from_the_crossover_not_a_band() {
        // σ = 0.5 → doubling s to 1.41 still clears the d = 17 crossover of 2.32.
        let quiet = check_at(0.5 * std::f64::consts::SQRT_2, 0.5);
        let out = report(&PfNoiseCheck { ll_mean: -1.0, ..quiet }, 17, 84);
        assert!(out.contains("Halving particles to 9600"), "{out}");
        // σ = 1.2 → halving would put s at 2.40, past the crossover: no hint,
        // even though the run itself clears the target.
        let borderline = check_at(1.2 * std::f64::consts::SQRT_2, 1.2);
        let out = report(&PfNoiseCheck { ll_mean: -1.0, ..borderline }, 17, 84);
        assert!(out.contains("ceiling above target"), "{out}");
        assert!(!out.contains("Halving particles"), "{out}");
    }

    /// Few observation times make the ceiling an upper bound, and the report
    /// has to say the direction of the error.
    #[test]
    fn a_short_series_downgrades_the_ceiling_to_an_upper_bound() {
        let c = check_at(0.5 * std::f64::consts::SQRT_2, 0.5);
        let out = report(&PfNoiseCheck { ll_mean: -12.0, ..c }, 17, 4);
        assert!(out.contains("upper bound"), "{out}");
        assert!(out.contains("reads high"), "{out}");
    }

    /// At the crossover the measurement cannot pick a side, and saying so is
    /// the point of reporting the interval at all.
    #[test]
    fn a_spread_at_the_crossover_is_unresolved() {
        let s = crossover_s(17);
        let c = check_at(s, s / std::f64::consts::SQRT_2);
        assert_eq!(ceiling_verdict(c.s, c.s_standard_error(), 17), CeilingVerdict::Unresolved);
        let out = report(&PfNoiseCheck { ll_mean: -12.0, ..c }, 17, 84);
        assert!(out.contains("unresolved"), "{out}");
        assert!(out.contains("crossover"), "{out}");
        // Both reads are printed and labelled.
        assert!(out.contains("1 SE, ~68%"), "{out}");
        assert!(out.contains("95% read"), "{out}");
    }

    /// A ceiling that rounds to zero must not read as a formatting artifact,
    /// and the remedy named must be one that moves `s` — never a longer chain,
    /// which buys nothing against an estimator-level ceiling.
    #[test]
    fn a_vanishing_ceiling_and_its_remedy_are_stated_plainly() {
        let out = report(&PfNoiseCheck { ll_mean: -72.6, ..check_at(9.4, 4.07) }, 2, 20);
        assert!(out.contains("2·Φ(-s/2) = <0.1%"), "{out}");
        assert!(out.contains("a longer chain does not help"), "{out}");
        assert!(out.contains("Raise particles"), "{out}");
    }

    /// The reported figure is not the `λ → 0` ceiling the formula derives —
    /// `s` is measured across a full proposal step — so the report has to say
    /// so on every branch, and the warning has to own that it can fire where a
    /// root does exist. Naming it a ceiling without that is a precision the
    /// measurement does not have.
    #[test]
    fn the_ceiling_is_reported_as_a_bound_not_as_the_limit() {
        let below = report(&PfNoiseCheck { ll_mean: -1.0, ..check_at(2.0 * std::f64::consts::SQRT_2, 2.0) }, 17, 84);
        let above = report(&PfNoiseCheck { ll_mean: -1.0, ..check_at(0.5 * std::f64::consts::SQRT_2, 0.5) }, 17, 84);
        let s = crossover_s(17);
        let at = report(&PfNoiseCheck { ll_mean: -1.0, ..check_at(s, s / std::f64::consts::SQRT_2) }, 17, 84);
        for (label, out) in [("below", &below), ("above", &above), ("at", &at)] {
            assert!(out.contains("not the λ→0 limit the formula derives"),
                "{label}: the scope of s must be stated:\n{out}");
            assert!(out.contains("conservative"), "{label}: {out}");
        }
        assert!(below.contains("can warn where a root does exist"),
            "the below-target branch must own its false-alarm mode:\n{below}");
    }

    /// gh#1010: the check measures the noise at the start point, so its
    /// warning may say what follows if the chains stay there, not that the
    /// whole run under-mixes. On the tutorial fit it warned with s = 11.37,
    /// and the chains then mixed at 34–38% acceptance once they moved.
    #[test]
    fn the_below_target_warning_claims_only_what_the_start_point_supports() {
        let out = report(&PfNoiseCheck { ll_mean: -74.8, ..check_at(11.37, 1.95) }, 2, 14);
        assert_eq!(ceiling_verdict(11.37, check_at(11.37, 1.95).s_standard_error(), 2),
            CeilingVerdict::Unreachable);
        for overclaim in ["however long it runs", "has no root and λ falls for the whole run"] {
            assert!(!out.contains(overclaim), "states {overclaim:?} as certain:\n{out}");
        }
        assert!(out.contains("at this point the filter noise caps acceptance"), "{out}");
        assert!(out.contains("check acceptance after warm-up"), "{out}");
        assert!(out.contains("which is one remedy"), "{out}");
    }

    /// The report says the pairs were independent evaluations, so a reader
    /// knows which spread `s` is.
    #[test]
    fn the_report_names_the_scheme_it_measured_under() {
        let plain = report(&PfNoiseCheck { ll_mean: -1.0, ..check_at(2.0, 1.41) }, 6, 30);
        assert!(plain.contains("independent evaluations"), "{plain}");
    }

    /// `θ'` is the chain's own first move: `z + proposal_sd·N(0,1)` on the
    /// transformed scale, deterministic in the seed, and it must actually move
    /// every estimated parameter.
    #[test]
    fn theta_prime_is_one_deterministic_draw_from_the_initial_proposal() {
        use sim::inference::types::Transform;
        let specs = vec![
            EstimatedSpec {
                name: "beta".into(), index: 0,
                transform: Transform::for_domain(0.001, 5.0, true).expect("domain"),
                written_start: Some(0.4),
            },
            EstimatedSpec {
                name: "gamma".into(), index: 1,
                transform: Transform::for_domain(0.01, 1.0, true).expect("domain"),
                written_start: Some(0.2),
            },
        ];
        let base = vec![0.4, 0.2, 999.0];
        let sd = vec![0.3, 0.3];
        let a = draw_proposed_theta(&base, &specs, &sd, 7);
        let b = draw_proposed_theta(&base, &specs, &sd, 7);
        assert_eq!(a, b, "the θ' draw must be deterministic in the seed");
        assert_ne!(a, draw_proposed_theta(&base, &specs, &sd, 8));
        assert!(a[0] != base[0] && a[1] != base[1], "both parameters must move: {a:?}");
        assert_eq!(a[2], base[2], "a non-estimated parameter must not move");
        // A zero step is a no-op up to the transform's θ → z → θ rounding,
        // which pins that the step is the multiplier.
        let still = draw_proposed_theta(&base, &specs, &[0.0, 0.0], 7);
        for (x, b) in still.iter().zip(&base) {
            assert!((x - b).abs() <= 1e-14 * b.abs(), "zero step moved {b} to {x}");
        }
    }

    /// Proposal test 15: the pre-run check's seed (and every seed derived from
    /// it for θ' and paired filter evaluations) differs from every chain's seed
    /// (`derive_chain_seed(fit_seed, chain_id)`) for chain counts up to 1024,
    /// and changing the number of pre-run draws leaves every chain's seed
    /// (and therefore its RNG stream) unchanged.
    #[test]
    fn preflight_seed_never_coincides_with_any_chain_seed() {
        for fit_seed in [0u64, 1, 2, 7, 42, 999_999, u64::MAX - 1, u64::MAX] {
            let pf_seed = preflight_seed(fit_seed);
            let theta_prime_seed = pf_seed ^ THETA_PRIME_STREAM;
            let chain_seeds: std::collections::HashSet<u64> = (0..1024usize)
                .map(|c| crate::util::derive_chain_seed(fit_seed, c))
                .collect();
            assert!(
                !chain_seeds.contains(&pf_seed),
                "fit_seed={fit_seed}: preflight_seed collided with a chain seed"
            );
            assert!(
                !chain_seeds.contains(&theta_prime_seed),
                "fit_seed={fit_seed}: theta_prime_seed collided with a chain seed"
            );
            for i in 0..(4 * NOISE_PAIRS) {
                let eval_seed = pf_seed.wrapping_add(i as u64);
                assert!(
                    !chain_seeds.contains(&eval_seed),
                    "fit_seed={fit_seed} pair_idx={i}: preflight eval seed collided with a chain seed"
                );
            }
        }
        // Varying the number of preflight pairs uses only `preflight_seed` and
        // cannot affect `derive_chain_seed(fit_seed, chain_id)` or any
        // StatefulRng initialized from it.
        let fit_seed = 42u64;
        let mut chain0_a = StatefulRng::new(crate::util::derive_chain_seed(fit_seed, 0));
        let mut pf_rng = StatefulRng::new(preflight_seed(fit_seed));
        for _ in 0..500 {
            let _ = pf_rng.normal();
        }
        let mut chain0_b = StatefulRng::new(crate::util::derive_chain_seed(fit_seed, 0));
        assert_eq!(
            (chain0_a.normal().to_bits(), chain0_a.normal().to_bits()),
            (chain0_b.normal().to_bits(), chain0_b.normal().to_bits()),
        );
    }
}
