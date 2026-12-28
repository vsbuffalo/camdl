//! Observation log-likelihood functions.
//!
//! These evaluate log p(y | projected, θ) for a single observation.

use std::f64::consts::PI;

// The special functions live in the `numerics` crate, which `external-harness`
// also uses, so the two compute them with one implementation.
pub use numerics::{digamma, lgamma, log_gamma_density, normal_cdf, normal_quantile};

/// Log-density of one overdispersion gamma multiplier `g ~ Γ(shape = dt/σ²,
/// scale = σ²/dt)`, the form recorded per overdispersed transition in a PGAS
/// trajectory.
///
/// Both the PGAS value path (`pgas::complete_data_loglik`, through
/// `pgas::fold_gamma_multiplier_log_density_substep`) and the gradient-path
/// energy (`pgas_grad::complete_data_loglik_grad`'s returned `log_p`) compute
/// this term by calling this function. That makes `complete_data_loglik_grad(θ).0
/// == complete_data_loglik(θ).total` hold f64-exactly for the gamma term, which
/// `gradient_check_overdisp.rs` asserts bit for bit.
///
/// `g.max(LOG_PROB_FLOOR)` floors only the `ln(g)` term: a gamma draw is
/// strictly positive in practice, and the floor guards `ln(0)` for a degenerate
/// draw without the `-∞` cliff that [`log_gamma_density`] takes. The difference
/// is deliberate: the floor is the convention for the overdispersion multiplier.
pub(crate) fn gamma_multiplier_log_density(shape: f64, scale: f64, g: f64) -> f64 {
    (shape - 1.0) * g.max(crate::inference::types::LOG_PROB_FLOOR).ln()
        - g / scale
        - shape * scale.ln()
        - lgamma(shape)
}

/// Gradient of negbin_logpmf w.r.t. (mu, k).
///
/// d/d(mu) = y/mu - (y+k)/(mu+k)
/// d/d(k) = ψ(y+k) - ψ(k) + ln(k/(k+mu)) + 1 - (y+k)/(k+mu)
pub fn negbin_logpmf_grad(y: f64, mu: f64, k: f64) -> (f64, f64) {
    // See the value sibling: NaN passes every `<=` guard. Return the zero
    // gradient of the -inf floor rather than a NaN that would poison the
    // NUTS Hamiltonian.
    if y.is_nan() || mu.is_nan() || k.is_nan() { return (0.0, 0.0); }
    if mu <= 0.0 || k <= 0.0 { return (0.0, 0.0); }
    let y = y.round().max(0.0);
    let d_mu = y / mu - (y + k) / (mu + k);
    let d_k = digamma(y + k) - digamma(k)
            + (k / (k + mu)).ln() + 1.0 - (y + k) / (k + mu);
    (d_mu, d_k)
}

/// Gradient of `beta_binomial_logpmf` w.r.t. (alpha, beta).
///
/// With ψ = digamma and log P = logC(n,k) + lgamma(k+α) + lgamma(n−k+β)
/// + lgamma(α+β) − lgamma(n+α+β) − lgamma(α) − lgamma(β):
///
///   ∂logP/∂α = ψ(k+α) − ψ(α) − ψ(n+α+β) + ψ(α+β)
///   ∂logP/∂β = ψ(n−k+β) − ψ(β) − ψ(n+α+β) + ψ(α+β)
///
/// `n` is the (integer) number of trials; only `α`, `β` are continuous
/// likelihood parameters, so the gradient is taken w.r.t. them. `k` is the
/// observed count. The combinatorial `logC(n,k)` term has no α/β dependence
/// and drops out. Mirrors the `(d_mu, d_k)` shape of `negbin_logpmf_grad`.
///
/// Returns `(0.0, 0.0)` outside the domain (`α < 0`, `β < 0`, `(α, β) = (0, 0)`,
/// non-finite shapes, or `k > n`), and at the impossible-outcome boundary points
/// (`α = 0, β > 0, k > 0` or `β = 0, α > 0, k < n`), matching the value
/// function's `NEG_INFINITY` floor. At the smooth one-sided boundary point
/// masses (`α = 0, β > 0 finite, k = 0` and `β = 0, α > 0 finite, k = n`),
/// returns the exact finite right-hand partial derivatives:
/// `∂log P(K=0)/∂α|_{α=0+} = ψ(β) − ψ(n + β)`, `∂/∂β = 0`, and symmetrically
/// for `k = n` at `β = 0+`.
pub fn beta_binomial_logpmf_grad(k: f64, n: f64, alpha: f64, beta: f64) -> (f64, f64) {
    // See the value sibling: NaN passes every `<=` guard. Return the zero
    // gradient of the -inf floor rather than a NaN that would poison the
    // NUTS Hamiltonian.
    if alpha.is_nan() || beta.is_nan() || k.is_nan() || n.is_nan() { return (0.0, 0.0); }
    if !alpha.is_finite() || !beta.is_finite() || n < 0.0 || k > n { return (0.0, 0.0); }
    let n_round = n.round().max(0.0);
    if n_round == 0.0 { return (0.0, 0.0); }
    let k = k.round().max(0.0);
    if alpha == 0.0 && beta > 0.0 {
        return if k == 0.0 { (digamma(beta) - digamma(n_round + beta), 0.0) } else { (0.0, 0.0) };
    }
    if beta == 0.0 && alpha > 0.0 {
        return if k == n_round { (0.0, digamma(alpha) - digamma(n_round + alpha)) } else { (0.0, 0.0) };
    }
    if alpha <= 0.0 || beta <= 0.0 { return (0.0, 0.0); }
    let psi_apb = digamma(alpha + beta);
    let psi_napb = digamma(n_round + alpha + beta);
    let d_alpha = digamma(k + alpha) - digamma(alpha) - psi_napb + psi_apb;
    let d_beta = digamma(n_round - k + beta) - digamma(beta) - psi_napb + psi_apb;
    (d_alpha, d_beta)
}

/// Gradient of normal_logpdf w.r.t. (mu, sigma).
///
/// Returns `(0.0, 0.0)` for any scale outside `(0, ∞)` — the gradient of the
/// constant `NEG_INFINITY` floor the value function returns there, as in the
/// other helpers. The NaN arm is written out rather than folded into `<=`: a
/// NaN comparison is false, so a bare `sigma <= 0.0` would let a NaN scale
/// through. Pinned by `gh645_normal_logpdf_rejects_a_non_finite_scale`.
pub fn normal_logpdf_grad(y: f64, mu: f64, sigma: f64) -> (f64, f64) {
    // A NaN location is rejected for the same reason as a NaN scale.
    if y.is_nan() || mu.is_nan() { return (0.0, 0.0); }
    if sigma.is_nan() || sigma <= 0.0 { return (0.0, 0.0); }
    let d_mu = (y - mu) / (sigma * sigma);
    let d_sigma = ((y - mu).powi(2) - sigma * sigma)
                / (sigma * sigma * sigma);
    (d_mu, d_sigma)
}

/// Gradient of `discretized_normal_logpmf_tol` w.r.t. (mean, variance).
///
/// This helper uses the same erfc-stable `prob` expression as
/// `discretized_normal_logpmf_tol`, so a NUTS Hamiltonian sees the same
/// potential and gradient regardless of which routine evaluates which term.
/// Computing `P` differently in the two (an erfc difference for the value, a
/// Φ difference for the gradient) makes them disagree in the tails, a
/// classical recipe for energy non-conservation and spurious divergences.
///
/// Symbolically: d/dθ log P = (1/P) · dP/dθ. The numerator `dP/dθ` is in
/// the φ-difference form (φ is well-conditioned across the real line,
/// and the gradient is *correctly* small when both φ values are tiny).
/// The denominator P uses the erfc-stable branches from
/// `discretized_normal_logpmf_tol`.
///
/// Tol-floor behaviour: when `prob` clamps to `tol`, `log(prob) = log(tol)`
/// is a constant in θ, so the gradient is 0. This matches what a clean
/// FD against the value function would compute, keeping the two symmetric in
/// the regime where the value is at the floor.
///
/// Domain:
/// - `variance` strictly negative, infinite, or `NaN` (or `y`/`mu` `NaN`)
///   returns `(0.0, 0.0)`, the gradient of the constant `NEG_INFINITY` that
///   [`discretized_normal_logpmf_tol`] returns there.
/// - `variance == 0.0` is an in-domain boundary (point-mass limit of the
///   discretized PMF): off the measure-zero half-integer jump points the
///   log-PMF is locally constant in `mu` (`∂/∂mu = 0`) and its right-hand
///   derivative w.r.t. `variance` decays super-exponentially to `0` while
///   being undefined at `0` itself. Returning `(0.0, 0.0)` matches the
///   boundary gradient convention of `poisson_logpmf_grad` at `lambda = 0`
///   and `negbin_logpmf_grad` at `mu = 0`, and prevents `0 / 0` NaNs in
///   gradient-based optimizers and samplers. Callers in `obs_model.rs` also
///   short-circuit before multiplying by `∂sd/∂θ` or `∂sd/∂projected`, which
///   may be `±∞` at `sd = 0` (e.g. `d/dx sqrt(x)` at `x = 0`).
pub fn discretized_normal_logpmf_grad(
    y: f64, mu: f64, variance: f64, tol: f64,
) -> (f64, f64) {
    // Matches the value sibling's NaN rejection. Without it a NaN `mu` would
    // return a NaN gradient, and a NaN `y` would be read as 0 by
    // `round().max(0.0)` and return a finite one, both beside a value of -inf.
    if y.is_nan() || mu.is_nan() { return (0.0, 0.0); }
    if !variance.is_finite() || variance <= 0.0 {
        return (0.0, 0.0);
    }
    let sigma = variance.sqrt().max(1e-10);
    let y = y.round().max(0.0);
    let z_hi = (y + 0.5 - mu) / sigma;
    let z_lo = (y - 0.5 - mu) / sigma;

    let npdf = |z: f64| (-0.5 * z * z).exp() / (2.0 * PI).sqrt();

    // erfc-stable prob — matches `discretized_normal_logpmf_tol` (q.v.
    // for the derivation of the branches).
    let prob_raw = if y <= 0.5 {
        normal_cdf(z_hi)
    } else if z_lo + z_hi >= 0.0 {
        // Upper tail — Q-form: 0.5·(erfc(z_lo/√2) − erfc(z_hi/√2)).
        0.5 * (libm::erfc(z_lo / std::f64::consts::SQRT_2)
             - libm::erfc(z_hi / std::f64::consts::SQRT_2))
    } else {
        // Lower tail — P-form: 0.5·(erfc(−z_hi/√2) − erfc(−z_lo/√2)).
        0.5 * (libm::erfc(-z_hi / std::f64::consts::SQRT_2)
             - libm::erfc(-z_lo / std::f64::consts::SQRT_2))
    };

    // Tol-floor symmetry with the value function: when `prob` floors, the
    // value is the constant log(tol) in θ and the gradient is zero.
    if prob_raw <= tol {
        return (0.0, 0.0);
    }
    let prob = prob_raw;

    let dp_dmu = if y <= 0.5 {
        -npdf(z_hi) / sigma
    } else {
        (npdf(z_lo) - npdf(z_hi)) / sigma
    };
    let d_mu = dp_dmu / prob;

    // dz/d(var) = -z / (2·var), so dΦ(z)/d(var) = -φ(z)·z / (2·var)
    let dp_dvar = if y <= 0.5 {
        -npdf(z_hi) * z_hi / (2.0 * variance)
    } else {
        (-npdf(z_hi) * z_hi + npdf(z_lo) * z_lo) / (2.0 * variance)
    };
    let d_var = dp_dvar / prob;

    (d_mu, d_var)
}

/// Gradient of poisson_logpmf w.r.t. rate.
pub fn poisson_logpmf_grad(k: f64, lambda: f64) -> f64 {
    // See the value sibling: NaN passes the `<=` guard.
    if k.is_nan() || lambda.is_nan() { return 0.0; }
    if lambda <= 0.0 { return 0.0; }
    k / lambda - 1.0
}

/// Negative binomial log-PMF.
///
/// Parameterization: mean = mu, size = k (dispersion parameter).
/// As k → ∞, NegBin(mu, k) → Poisson(mu).
///
/// log p(y | mu, k) = lgamma(y+k) - lgamma(y+1) - lgamma(k)
///                   + k·log(k/(k+mu)) + y·log(mu/(k+mu))
pub fn negbin_logpmf(y: f64, mu: f64, k: f64) -> f64 {
    // A NaN argument is false for every `<=` / `<` comparison below, so
    // without this it walks past the domain guard into lgamma/ln and returns
    // NaN. A NaN poisons every downstream sum; the -inf floor kills one
    // particle. Checked first because a zero has its own meaning in the
    // guards that follow.
    if y.is_nan() || mu.is_nan() || k.is_nan() { return f64::NEG_INFINITY; }
    if mu <= 0.0 {
        return if y.round() == 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if k <= 0.0 { return f64::NEG_INFINITY; }

    let y = y.round().max(0.0);
    let p = k / (k + mu);

    lgamma(y + k) - lgamma(y + 1.0) - lgamma(k)
        + k * p.ln()
        + y * (1.0 - p).ln()
}

/// Stable two-term log-sum-exp of already-logged terms:
/// `log(exp(la) + exp(lb))`, with `-inf` inputs handled.
fn log_add_exp(la: f64, lb: f64) -> f64 {
    if la == f64::NEG_INFINITY { return lb; }
    if lb == f64::NEG_INFINITY { return la; }
    let m = la.max(lb);
    m + ((la - m).exp() + (lb - m).exp()).ln()
}

/// Zero-inflated Negative-Binomial log-PMF.
///
/// A structural-zero mass `pi ∈ [0, 1]` mixed with `NegBinomial(mu, k)`:
///   `P(Y = 0)   = pi + (1 - pi)·f_NB(0)`
///   `P(Y = j>0) = (1 - pi)·f_NB(j)`
/// where `f_NB(·; mu, k)` is [`negbin_logpmf`]'s distribution. `pi = 0` recovers
/// the plain NegBinomial exactly. A `pi` outside `[0, 1]` (see
/// [`is_probability`]) is not a mixture weight: it is a domain violation and
/// returns `NEG_INFINITY`, rather than being clamped to a boundary the model
/// did not ask for.
pub fn zi_negbin_logpmf(y: f64, mu: f64, k: f64, pi: f64) -> f64 {
    // The mixture cannot inherit the base's rejection: at `y = 0` it computes
    // `log_add_exp(ln pi, ln(1-pi) + base)`, and a `-inf` base leaves the
    // finite `ln pi` — a plausible score for an invalid parameter. So the
    // domain check belongs here as well as in the base, not only in it.
    if y.is_nan() || mu.is_nan() || k.is_nan() { return f64::NEG_INFINITY; }
    // Clamping would score `pi = 1.3` with an observed zero at
    // log-probability 0, and `pi = -0.3` as the plain NegBinomial. A NaN
    // `pi` is not a probability either, so this is also its rejection.
    if !is_probability(pi) { return f64::NEG_INFINITY; }
    let base = negbin_logpmf(y, mu, k); // log f_NB(y)
    if y.round() == 0.0 {
        let log_pi = if pi > 0.0 { pi.ln() } else { f64::NEG_INFINITY };
        let log_rest = if pi < 1.0 { (1.0 - pi).ln() + base } else { f64::NEG_INFINITY };
        log_add_exp(log_pi, log_rest)
    } else if pi < 1.0 {
        (1.0 - pi).ln() + base
    } else {
        // pi == 1: all mass at zero, so any positive count is impossible.
        f64::NEG_INFINITY
    }
}

/// Gradient of [`zi_negbin_logpmf`] w.r.t. `(mu, k, pi)`.
///
/// Write `f0 = f_NB(0 | mu, k)` and `S = pi + (1 - pi)*f0`, and let `w = pi/S`
/// be the posterior probability that an observed zero is structural rather
/// than drawn from the NegBinomial base. For `y > 0` no structural zero is
/// possible, so `w = 0`. Then
///
/// ```text
/// d/d(mu) = (1 - w) * d log f_NB(y | mu, k)/d(mu)
/// d/d(k)  = (1 - w) * d log f_NB(y | mu, k)/d(k)
/// d/d(pi) = (1 - f0)/S      for y = 0
///           -1/(1 - pi)     for y > 0
/// ```
///
/// The `(1 - w)` form is used rather than differentiating
/// `log(pi + (1 - pi)*f0)` term by term because `1 - w` is recovered as
/// `exp(log_rest - log_S)` from the same `log_add_exp` the scoring path
/// computes, so the value and the gradient cannot disagree about `S`, and an
/// underflowing `f0` never becomes the numerator and denominator of a ratio.
///
/// A domain violation returns zeros, matching [`negbin_logpmf_grad`]: the
/// companion density already returns `-inf` there, and that is what drives
/// rejection. At `pi -> 0` with a vanishing `f0`, `d/d(pi)` is genuinely large
/// (it approaches `1/f0`) — that is the true derivative at the boundary, not a
/// numerical artifact. When the ratio's true value exceeds what a double can
/// carry (both `pi` and `f0` underflowing), it saturates at
/// `exp(ZI_LOG_D_PI_CAP)` rather than `+inf` — see that constant's rationale.
///
/// Validated against base R's `dnbinom` and `numDeriv` (Richardson) by
/// `tests/zinb_oracle.rs`; regenerate the fixture with
/// `scripts/gen_zinb_gradient_fixture.R`.
pub fn zi_negbin_logpmf_grad(y: f64, mu: f64, k: f64, pi: f64) -> (f64, f64, f64) {
    // Matches the value sibling's rejection, so the pair cannot disagree: a
    // constant -inf floor has a zero gradient in every coordinate, including
    // d/d(pi), which the `mu <= 0.0` guard below leaves nonzero for a NaN.
    if y.is_nan() || mu.is_nan() || k.is_nan() { return (0.0, 0.0, 0.0); }
    // Cap on the log of the `d/d(pi)` ratio `(1 - f0)/S`. When both `pi` and
    // `f0` underflow in linear space, `log S` stays finite but the ratio's
    // true value exceeds `f64::MAX`; forming it uncapped yields `+inf`, and
    // the chain-rule accumulator then produces `inf * 0.0 = NaN` for every
    // estimated parameter absent from `pi`'s gradient map — a finite
    // log-density paired with a NaN gradient. `exp(709)` ≈ 8.2e307 is the
    // largest power of e below `f64::MAX`; saturating there keeps the
    // restoring direction and only engages where `log S < -709`, i.e. logit
    // positions the prior gradient dominates long before. pscl 1.5.9
    // (`R/zeroinfl.R`, `gradNegBin`) and statsmodels 0.14.6
    // (`GenericZeroInflated.score_obs`) compute the same score but
    // differentiate with respect to the linear predictor of `pi` (logit by
    // default in pscl, the only analytic case in statsmodels). There the
    // y = 0 term `pi(1−pi)(1−f0)/S` is bounded by 1, and statsmodels also
    // clips `pi` to `[ε, 1−ε]`. This kernel differentiates with respect to
    // `pi` itself, because `pi` is an arbitrary expression behind the generic
    // transform seam, so it caps the ratio instead.
    const ZI_LOG_D_PI_CAP: f64 = 709.0;
    if mu <= 0.0 || k <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    // A `pi` outside `[0, 1]`, NaN included, is where the value function
    // scores -inf, and the gradient of that constant floor is zero, as in
    // `normal_logpdf_grad`. Past this guard `pi` is a probability. Without it
    // a NaN fails every comparison below and sends a NaN d/d(pi) into the
    // accumulator, and clamping an out-of-range `pi` and differentiating at
    // the boundary would give `d/d(pi) = (1 - f0)` at `pi = 1.3` with an
    // observed zero, a nonzero push at a point that is not a distribution.
    if !is_probability(pi) {
        return (0.0, 0.0, 0.0);
    }
    // Round only — no clamp to zero — so the branch below matches the value
    // function's `y.round() == 0.0` test: a negative y goes down the
    // positive-count branch on both sides (where the NB base's internal clamp
    // handles it identically for value and gradient).
    let y = y.round();
    let (d_mu_nb, d_k_nb) = negbin_logpmf_grad(y, mu, k);

    if y != 0.0 {
        // pi == 1 puts all mass at zero, so a positive count has density zero
        // and no finite gradient; the log-density is -inf and rejects.
        if pi >= 1.0 {
            return (0.0, 0.0, 0.0);
        }
        return (d_mu_nb, d_k_nb, -1.0 / (1.0 - pi));
    }

    let log_f0 = negbin_logpmf(0.0, mu, k);
    let log_pi = if pi > 0.0 { pi.ln() } else { f64::NEG_INFINITY };
    let log_rest = if pi < 1.0 { (1.0 - pi).ln() + log_f0 } else { f64::NEG_INFINITY };
    let log_s = log_add_exp(log_pi, log_rest);
    if !log_s.is_finite() {
        return (0.0, 0.0, 0.0);
    }
    // 1 - w = (1 - pi)*f0 / S, formed in log space so it stays in [0, 1].
    let one_minus_w = (log_rest - log_s).exp();
    // 1 - f0 = -expm1(log f0), exact even when f0 is within an ulp of 1; the
    // ratio (1 - f0)/S is then formed in log space and capped, because its
    // true value can exceed f64::MAX when S underflows (see ZI_LOG_D_PI_CAP).
    let log_one_minus_f0 = (-log_f0.exp_m1()).ln();
    let d_pi = (log_one_minus_f0 - log_s).min(ZI_LOG_D_PI_CAP).exp();
    (one_minus_w * d_mu_nb, one_minus_w * d_k_nb, d_pi)
}

/// Normal log-PDF.
///
/// log p(y | mu, sigma) = -0.5·((y-mu)/sigma)² - log(sigma) - 0.5·log(2π)
///
/// A scale outside `(0, ∞)` is a domain violation and returns `NEG_INFINITY`,
/// as every other domain violation in this module does. The NaN arm is written
/// out rather than folded into `<=`: a NaN comparison is false, so a bare
/// `sigma <= 0.0` would let NaN fall through to the arithmetic and return a
/// NaN log-density — not a score at all, and one that compares false against
/// every threshold downstream instead of being rejected. Pinned by
/// `gh645_normal_logpdf_rejects_a_non_finite_scale`.
pub fn normal_logpdf(y: f64, mu: f64, sigma: f64) -> f64 {
    // A NaN location is rejected for the same reason as a NaN scale.
    if y.is_nan() || mu.is_nan() { return f64::NEG_INFINITY; }
    if sigma.is_nan() || sigma <= 0.0 { return f64::NEG_INFINITY; }
    -0.5 * ((y - mu) / sigma).powi(2) - sigma.ln() - 0.5 * (2.0 * PI).ln()
}

/// Floor on the discretized-Normal probability before the log;
/// `ln(1e-18) ≈ −41.4`. The value is the `tol` of the He et al. (2010) measles
/// measurement model in King and Ionides's course code
/// (`github.com/kingaa/sbied`, `measles/codes.R` at commit `4edbea1`), which
/// adds it to the probability where this code floors the probability at it.
/// It is unrelated to the `tol` argument of pomp's `pfilter`, which defaulted
/// to `1e-17` and was removed in pomp 3.0.0. The observation model
/// (`obs_model.rs`) passes this value at every call, and no option changes it.
pub const DEFAULT_TOL: f64 = 1e-18;

/// Discretized Normal log-PMF, the case-report model of He, Ionides & King
/// (2010), "Plug-and-play inference for disease dynamics: measles in large and
/// small populations as a case study", J. R. Soc. Interface 7(43):271–283,
/// doi:10.1098/rsif.2009.0151, appendix A, eq. (A6).
///
/// P(y | mean, variance) = Φ((y+0.5-μ)/σ) - Φ((y-0.5-μ)/σ)  for y > 0
///                        = Φ((0.5-μ)/σ)                       for y = 0
///
/// The ±0.5 continuity correction discretizes a continuous Normal
/// onto integer case counts. The variance is typically heteroscedastic:
///
///   variance = ρ·C·(1 - ρ + ψ²·ρ·C)
///
/// where C is the true incidence projection, ρ is reporting probability,
/// and ψ is the overdispersion coefficient. This gives tight observations
/// during inter-epidemic troughs (binomial sampling dominates) and loose
/// observations during peaks (correlated reporting noise dominates).
pub fn discretized_normal_logpmf(y: f64, mean: f64, variance: f64) -> f64 {
    discretized_normal_logpmf_tol(y, mean, variance, DEFAULT_TOL)
}

/// Discretized Normal log-PMF with configurable tolerance floor.
///
/// `tol` is the minimum probability before taking log. At 1e-18 (pomp's
/// default), particles that predict ~0 when data shows 80 get log-weight
/// ≈ -41 regardless of exactly how wrong they are. At 1e-300, the gap
/// between "zero" and "nearly zero" is 650 log-units, which collapses ESS.
///
/// For large-population models (London measles), 1e-18 is correct.
/// For small-population models where observing 3 vs 0 is informative,
/// a tighter tolerance (e.g., 1e-30) preserves that signal.
///
/// # Domain and `sd = 0` limit
///
/// 1. `normal(mean, sd)` in camdl is a **probability mass function** on
///    non-negative integers — `P(y) = Φ((y + 0.5 − μ)/σ) − Φ((y − 0.5 − μ)/σ)`
///    for `y > 0` and `P(0) = Φ((0.5 − μ)/σ)`, floored at `tol` — not a
///    continuous density.
/// 2. A continuous Normal density is unbounded as `σ → 0⁺` (its height scales
///    as `1/σ`), which is why continuous-Normal implementations must either
///    reject `σ = 0` (Stan Math v5.1.0 `stan/math/prim/prob/normal_lpdf.hpp`
///    `normal_lpdf` calls `check_positive` and `normal_rng.hpp` `normal_rng`
///    calls `check_positive_finite`) or return `+∞` at `y = μ` (R 4.6.1
///    `src/nmath/dnorm.c` `dnorm4`, while `src/nmath/rnorm.c` `rnorm` returns
///    `μ` without calling `norm_rand()`; pomp 6.4's discretized Normal in
///    `tests/external/cases/he2010_forward/reference/reference.R` adds
///    `+ 1e-18` to `sqrt(v)` in both `dmeasure` and `rmeasure`). By contrast, a
///    probability mass is bounded by 1 and has a well-defined limit as
///    `σ → 0⁺`: a point mass on the non-negative integer nearest `μ`, with
///    every miss floored at `tol` (`ln(tol) ≈ −41.4` at `tol = 1e-18`).
/// 3. Excluding `σ = 0` does not stop an optimizer from shrinking the scale:
///    any arbitrarily small `σ > 0` already scores `0.0` whenever every count
///    lies within `0.5` of `μ`, and shrinking `σ` is not rewarded when the
///    model misses because each miss costs `ln(tol)`. Keeping `σ = 0` in domain
///    makes the log-PMF continuous at `σ = 0` except at half-integer means
///    `μ = k + 0.5`, where the `σ → 0⁺` limit puts probability `1/2` on each of
///    `k` and `k + 1` while the rounding rule at `σ = 0` picks one neighbour.
/// 4. Invalid scales (`NaN`, negative, or infinite `sd`/`variance`) and `NaN`
///    (or non-finite at `variance = 0`) means remain strictly refused
///    (`NEG_INFINITY` here, `SampleUndefined` in sampling): those are
///    modelling or numerical errors, not a boundary of the distribution. Do
///    not floor an invalid variance into the domain.
/// 5. **Half-integer means & gradients.** At `variance == 0.0`, the target
///    count is `max(0, round(mean))` (half away from zero, Rust `f64::round`),
///    matching both the positive-`sd` sampler (`draw.round().max(0.0)`) and
///    count-observation rounding (`y.round().max(0.0)`). Scoring gives `0.0`
///    when `y == target` and `tol.ln()` otherwise, and sampling returns
///    `target` with zero RNG consumed, so scoring and sampling share the
///    exact same rule everywhere. The derivative w.r.t. variance is undefined
///    at `0`; [`discretized_normal_logpmf_grad`] returns `(0.0, 0.0)` there
///    and callers in `obs_model.rs` short-circuit before multiplying by
///    `∂sd/∂θ` or `∂sd/∂projected`.
pub fn discretized_normal_logpmf_tol(y: f64, mean: f64, variance: f64, tol: f64) -> f64 {
    // The `p.max(tol)` floor below would launder a NaN mean — `f64::max`
    // returns the non-NaN operand, so an invalid mean would score a finite
    // `ln(tol)` rather than rejecting. Reject here, before any floor can see it.
    if y.is_nan() || mean.is_nan() { return f64::NEG_INFINITY; }
    if !variance.is_finite() || variance < 0.0 {
        return f64::NEG_INFINITY;
    }
    let y = y.round().max(0.0);
    if variance == 0.0 {
        if !mean.is_finite() {
            return f64::NEG_INFINITY;
        }
        let target = mean.round().max(0.0);
        return if y == target { 0.0 } else { tol.ln() };
    }
    // Past the guard `variance` is finite and strictly positive, so this floor
    // only clamps a *valid* sub-1e-30 variance; it cannot swallow a NaN or
    // negative variance, and the sd it produces is positive by construction.
    let sd = variance.max(1e-30).sqrt();

    // An erfc-based interval that subtracts two *small* values rather than
    // two *near-1* values:
    //
    //   For z ≥ 0:  Φ(z) = 1 − 0.5·erfc(z/√2),  Q(z) := 0.5·erfc(z/√2) is small.
    //   For z ≤ 0:  Φ(z) = 0.5·erfc(−z/√2),    P(z) := 0.5·erfc(−z/√2) is small.
    //
    //   * Upper tail (z_lo + z_hi ≥ 0): Φ(z_hi) − Φ(z_lo)
    //     = (1 − Q(z_hi)) − (1 − Q(z_lo)) = Q(z_lo) − Q(z_hi)
    //     = 0.5·(erfc(z_lo/√2) − erfc(z_hi/√2))
    //   * Lower tail (z_lo + z_hi < 0): Φ(z_hi) − Φ(z_lo) = P(z_hi) − P(z_lo)
    //     = 0.5·(erfc(−z_hi/√2) − erfc(−z_lo/√2))
    //
    // Both forms feed erfc with *positive* arguments — erfc(large positive)
    // is tiny, no cancellation against 2.0. Calling erfc with negative
    // arguments instead gives erfc ≈ 2 − tiny, which cancels when
    // subtracted: at z_lo = 9.5, z_hi = 10 that form returns 0, where this
    // one returns 1.04e-21, the value an mpmath-precise reference gives.
    let prob = if y > 0.0 {
        let z_lo = (y - 0.5 - mean) / sd;
        let z_hi = (y + 0.5 - mean) / sd;
        let p = if z_lo + z_hi >= 0.0 {
            // Upper tail — both Φ values near 1. Use Q-form: erfc of
            // positive args (since z_lo + z_hi ≥ 0 ⇒ z_hi > 0; z_lo
            // may be ≤ 0 in the straddle case, where Q(z_lo) = 1 − tiny,
            // still no cancellation against the small Q(z_hi)).
            0.5 * (libm::erfc(z_lo / std::f64::consts::SQRT_2)
                 - libm::erfc(z_hi / std::f64::consts::SQRT_2))
        } else {
            // Lower tail — both Φ values near 0. Use P-form: erfc of
            // negated args (since z_lo + z_hi < 0 ⇒ z_lo < 0; the −z's
            // are positive, erfc returns tiny values).
            0.5 * (libm::erfc(-z_hi / std::f64::consts::SQRT_2)
                 - libm::erfc(-z_lo / std::f64::consts::SQRT_2))
        };
        p.max(tol)
    } else {
        normal_cdf((0.5 - mean) / sd).max(tol)
    };

    prob.ln()
}

/// Binomial log-PMF: log P(X = k) where X ~ Binom(n, p).
///
/// log p(k | n, p) = lgamma(n+1) - lgamma(k+1) - lgamma(n-k+1)
///                  + k·log(p) + (n-k)·log(1-p)
///
/// Used by PGAS for transition density evaluation, by the Binomial
/// observation family and by the Binomial initial-state law.
pub fn binom_logpmf(k: u64, n: u64, p: f64) -> f64 {
    // See `beta_binomial_logpmf`: zero trials, one possible outcome, exactly 0.
    if n == 0 { return if k == 0 { 0.0 } else { f64::NEG_INFINITY }; }
    // A NaN `p` is false for the `<=` / `>=` comparisons below, so without
    // this it walks past them into ln and returns NaN. Checked first because
    // `p == 0.0` and `p == 1.0` have their own meanings in the guards that
    // follow. (`k > n` is u64 and unaffected.)
    if p.is_nan() { return f64::NEG_INFINITY; }
    if k > n { return f64::NEG_INFINITY; }
    // Both endpoints are in-domain for a probability, so each returns its
    // limiting value rather than refusing: `p == 0` admits only `k == 0`,
    // `p == 1` only `k == n`. Stan agrees -- `binomial_lpmf.hpp` validates
    // theta with `check_bounded(..., 0.0, 1.0)`, which is inclusive. This is
    // the boundary `beta_binomial_logpmf` deliberately does *not* mirror at its
    // own zero shapes; the comment on that guard says why.
    if p <= 0.0 { return if k == 0 { 0.0 } else { f64::NEG_INFINITY }; }
    if p >= 1.0 { return if k == n { 0.0 } else { f64::NEG_INFINITY }; }
    lgamma(n as f64 + 1.0) - lgamma(k as f64 + 1.0) - lgamma((n - k) as f64 + 1.0)
        + k as f64 * p.ln() + (n - k) as f64 * (1.0 - p).ln()
}

/// True iff `p` is a probability: in the closed interval `[0, 1]`, both
/// endpoints included (Stan's `check_bounded(..., 0.0, 1.0)` is inclusive
/// too). NaN is not. No tolerance: a `p` one ulp above 1 is out of the domain.
///
/// The one domain test for a probability argument of an observation family:
/// the value function, the `-inf` classifier and the sampler of the Bernoulli,
/// zero-inflated NegBinomial and Binomial families all ask it, so they cannot
/// disagree about which `p` is impossible.
pub(crate) fn is_probability(p: f64) -> bool {
    (0.0..=1.0).contains(&p)
}

/// True iff `n` can be a trial count: a number that is not negative. NaN is
/// not. Rounding to an integer happens after this test, so a negative `n`
/// is not read as zero trials.
///
/// The one domain test for the `n` of the binomial and beta-binomial
/// observation families: the value function, the gradients and the `-inf`
/// classifier all ask it, so they cannot disagree about which `n` is
/// impossible.
pub(crate) fn is_trial_count(n: f64) -> bool {
    n >= 0.0
}

/// Bernoulli log-PMF: `log P(Y = y)` where `Y ~ Bernoulli(p)` and any `y > 0.5`
/// counts as a success.
///
/// A `p` outside `[0, 1]` (see [`is_probability`]) is a domain violation and
/// returns `NEG_INFINITY`, as every other domain violation in this module does.
/// It almost always means a mis-specified projection — a rate where a
/// probability was meant, a missing `/ N` — and clamping it into `[0, 1]`
/// would score `p = 1.3` exactly as `p = 1` and fit on. Rejecting it also
/// rules out the positive log-probability an unguarded `ln(p)` would give an
/// out-of-range `p`.
///
/// Deliberately not `binom_logpmf(y, 1, p)`: inside the domain this family
/// *floors* the probability at
/// [`LOG_PROB_FLOOR`](crate::inference::types::LOG_PROB_FLOOR), so the
/// impossible corner of an in-domain `p` (`p = 0` with `y = 1`) scores a large
/// finite penalty rather than `-inf`.
pub fn bernoulli_logpmf(y: f64, p: f64) -> f64 {
    // `f64::max` returns the non-NaN operand, so the floor below would
    // launder a NaN into a finite `ln(LOG_PROB_FLOOR) ≈ −690.8`.
    // `is_probability` is false for a NaN `p`; a NaN `y` is checked here.
    // Both before the floor, as the other families check before theirs.
    if y.is_nan() || !is_probability(p) { return f64::NEG_INFINITY; }
    let floor = crate::inference::types::LOG_PROB_FLOOR;
    if y > 0.5 { p.max(floor).ln() } else { (1.0 - p).max(floor).ln() }
}

/// Beta-Binomial log-PMF.
///
/// log p(k | n, alpha, beta) = lgamma(n+1) - lgamma(k+1) - lgamma(n-k+1)
///                            + log B(k+alpha, n-k+beta) - log B(alpha, beta)
///
/// where log B(a, b) = lgamma(a) + lgamma(b) - lgamma(a+b).
///
/// Models overdispersed count observations when the per-trial
/// success probability itself varies (e.g., household- or
/// cluster-level variation in reporting probability).
pub fn beta_binomial_logpmf(k: u64, n: u64, alpha: f64, beta: f64) -> f64 {
    // Zero trials: exactly one possible outcome, so the pmf is exactly 1 and
    // this is exactly 0 for every parameter value -- `C(0,0) = 1` and the beta
    // ratio `B(a,b)/B(a,b) = 1` cancel. Surveillance data carries `n = 0`
    // whenever no one was examined that day, which is routine, not malformed.
    //
    // First, before the shape parameters are read, for two reasons. The general
    // formula below reaches 0 only to lgamma round-off, where a hole
    // contributes a literal 0.0 -- and a zero-effort row and a missing row must
    // be bit-identical, since they differ only in what they claim about the
    // world, not in what they contribute. And a model whose mean is written
    // `k * projected / denom` has NaN shapes exactly here, which the NaN guard
    // below scores -inf; reading them at all would turn a certain outcome
    // into an impossible one. Stan agrees: `check_nonnegative` admits N = 0 and
    // `beta_binomial_lpmf(0 | N=0, ..)` measures 0 across the parameter range.
    if n == 0 { return if k == 0 { 0.0 } else { f64::NEG_INFINITY }; }
    // A NaN argument is false for every `<=` / `<` comparison below, so
    // without this it walks past the domain guard into lgamma/ln and returns
    // NaN. A NaN poisons every downstream sum; the -inf floor kills one
    // particle.
    if alpha.is_nan() || beta.is_nan() { return f64::NEG_INFINITY; }
    if k > n { return f64::NEG_INFINITY; }
    // One-sided boundary point-mass limits (gh#1456):
    //
    // Under the `(mean, concentration)` parameterization (`alpha = mean * phi`,
    // `beta = (1 - mean) * phi`), discrete stochastic flow ratios routinely hit
    // exact `mean = 0` (`0 / positive` -> `alpha = 0, beta = phi > 0`) or exact
    // `mean = 1` (`positive / positive` -> `alpha = phi > 0, beta = 0`).
    //
    // Taking the exact limit at fixed finite positive opposite shape:
    //   lim_{alpha -> 0+} P(K = k | n, alpha, beta) = 1_{k = 0}
    //   lim_{beta  -> 0+} P(K = k | n, alpha, beta) = 1_{k = n}
    // matching `binom_logpmf` at `p = 0` and `p = 1`.
    //
    // This is an intentional, narrow departure from Stan's strict-positive
    // validator (`check_positive_finite` in `beta_binomial_lpmf.hpp`) for the
    // two well-defined one-sided limits only. When BOTH shapes are zero
    // (`concentration = 0`, where the limit depends on the path ratio
    // `alpha / (alpha + beta)`), or when either shape is negative or infinite,
    // the distribution stays out of domain (`-inf`).
    if alpha == 0.0 && beta > 0.0 && beta.is_finite() {
        return if k == 0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if beta == 0.0 && alpha > 0.0 && alpha.is_finite() {
        return if k == n { 0.0 } else { f64::NEG_INFINITY };
    }
    if alpha <= 0.0 || beta <= 0.0 || !alpha.is_finite() || !beta.is_finite() {
        return f64::NEG_INFINITY;
    }
    let lbeta = |a: f64, b: f64| lgamma(a) + lgamma(b) - lgamma(a + b);
    lgamma(n as f64 + 1.0) - lgamma(k as f64 + 1.0) - lgamma((n - k) as f64 + 1.0)
        + lbeta(k as f64 + alpha, (n - k) as f64 + beta)
        - lbeta(alpha, beta)
}

/// Beta log-density for a continuous proportion `x ∈ (0, 1)`, mean-linked.
///
/// With shape parameters `a = mean·φ`, `b = (1 − mean)·φ` (so `a + b = φ`, the
/// concentration):
///
///   log f(x | mean, φ) = (a−1)·ln x + (b−1)·ln(1−x) + lgamma(φ) − lgamma(a) − lgamma(b)
///
/// Models an observed rate / coverage / positivity given directly as a fraction
/// (not a `k`-of-`n` count — that is [`beta_binomial_logpmf`]). Returns
/// `NEG_INFINITY` outside the open unit interval or for a non-positive shape.
pub fn beta_logpdf(x: f64, mean: f64, concentration: f64) -> f64 {
    // A NaN argument is false for every `<=` / `<` comparison below, so
    // without this it walks past the domain guard into lgamma/ln and returns
    // NaN. A NaN poisons every downstream sum; the -inf floor kills one
    // particle. (No zero branch here — a zero shape is simply -inf.)
    if mean.is_nan() || concentration.is_nan() { return f64::NEG_INFINITY; }
    if !(x > 0.0 && x < 1.0) {
        return f64::NEG_INFINITY;
    }
    let a = mean * concentration;
    let b = (1.0 - mean) * concentration;
    if a <= 0.0 || b <= 0.0 {
        return f64::NEG_INFINITY;
    }
    (a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln() + lgamma(concentration) - lgamma(a)
        - lgamma(b)
}

/// Gradient of `beta_logpdf` w.r.t. (mean, concentration).
///
/// With ψ = digamma, `a = mean·φ`, `b = (1 − mean)·φ` (so `a + b = φ`):
///
///   ∂log f/∂mean = φ·[ln x − ln(1−x) − ψ(a) + ψ(b)]
///   ∂log f/∂φ    = mean·(ln x − ψ(a)) + (1−mean)·(ln(1−x) − ψ(b)) + ψ(φ)
///
/// The `lgamma(a+b) = lgamma(φ)` term contributes `ψ(φ)·∂φ/∂θ` — zero for the
/// mean partial (a+b is constant in mean), one for the concentration partial.
/// Returns `(0.0, 0.0)` outside the domain, matching the value function's
/// `NEG_INFINITY` clamp — the gradient of a constant `-inf` floor is zero, as in
/// the other helpers.
pub fn beta_logpdf_grad(x: f64, mean: f64, concentration: f64) -> (f64, f64) {
    let a = mean * concentration;
    let b = (1.0 - mean) * concentration;
    // Every domain arm carries its own NaN test: a NaN compares false against
    // `<=` and `>=` alike, so the bare comparisons would let a NaN observation
    // or a NaN shape walk into `ln`/`digamma` and return a NaN gradient. `a`
    // and `b` are NaN whenever `mean` or `concentration` is, so testing them
    // covers the arguments too.
    if x.is_nan()
        || x <= 0.0
        || x >= 1.0
        || a.is_nan()
        || a <= 0.0
        || b.is_nan()
        || b <= 0.0
    {
        return (0.0, 0.0);
    }
    let lx = x.ln();
    let l1mx = (1.0 - x).ln();
    let psi_a = digamma(a);
    let psi_b = digamma(b);
    let d_mean = concentration * (lx - l1mx - psi_a + psi_b);
    let d_concentration =
        mean * (lx - psi_a) + (1.0 - mean) * (l1mx - psi_b) + digamma(concentration);
    (d_mean, d_concentration)
}

/// Poisson log-PMF.
///
/// log p(y | lambda) = y·log(lambda) - lambda - lgamma(y+1)
pub fn poisson_logpmf(y: f64, lambda: f64) -> f64 {
    // A NaN argument is false for every `<=` / `<` comparison below, so
    // without this it walks past the domain guard into lgamma/ln and returns
    // NaN. A NaN poisons every downstream sum; the -inf floor kills one
    // particle. Checked first because a zero has its own meaning in the
    // guards that follow.
    if y.is_nan() || lambda.is_nan() { return f64::NEG_INFINITY; }
    if lambda <= 0.0 {
        return if y.round() == 0.0 { 0.0 } else { f64::NEG_INFINITY };
    }
    let y = y.round().max(0.0);
    y * lambda.ln() - lambda - lgamma(y + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beta_logpdf_grad_matches_finite_difference() {
        // Analytic ∂/∂(mean, concentration) vs central finite differences of the
        // value function — the FD oracle is ground truth for the digamma-based
        // analytic gradient (gh#440).
        let h = 1e-6;
        for &(x, mean, conc) in &[
            (0.3_f64, 0.4_f64, 20.0_f64),
            (0.7, 0.5, 5.0),
            (0.15, 0.2, 50.0),
            (0.85, 0.75, 8.0),
        ] {
            let (d_mean, d_conc) = beta_logpdf_grad(x, mean, conc);
            let fd_mean =
                (beta_logpdf(x, mean + h, conc) - beta_logpdf(x, mean - h, conc)) / (2.0 * h);
            let fd_conc =
                (beta_logpdf(x, mean, conc + h) - beta_logpdf(x, mean, conc - h)) / (2.0 * h);
            assert!(
                (d_mean - fd_mean).abs() < 1e-4,
                "∂/∂mean at (x={x}, mean={mean}, conc={conc}): analytic {d_mean}, FD {fd_mean}"
            );
            assert!(
                (d_conc - fd_conc).abs() < 1e-4,
                "∂/∂conc at (x={x}, mean={mean}, conc={conc}): analytic {d_conc}, FD {fd_conc}"
            );
        }
    }

    #[test]
    fn beta_logpdf_value_and_domain() {
        // Beta(a=b=1) ≡ Uniform(0,1): mean=0.5, conc=2 ⇒ logpdf = 0 on the interior.
        for &x in &[0.1_f64, 0.5, 0.9] {
            assert!(beta_logpdf(x, 0.5, 2.0).abs() < 1e-9, "Uniform beta logpdf at {x}");
        }
        // Outside the open unit interval → −inf; gradient of the floor is 0.
        assert_eq!(beta_logpdf(0.0, 0.4, 20.0), f64::NEG_INFINITY);
        assert_eq!(beta_logpdf(1.0, 0.4, 20.0), f64::NEG_INFINITY);
        assert_eq!(beta_logpdf(-0.1, 0.4, 20.0), f64::NEG_INFINITY);
        assert_eq!(beta_logpdf_grad(0.0, 0.4, 20.0), (0.0, 0.0));
        let (gm, gc) = beta_logpdf_grad(0.3, 0.4, 20.0);
        assert!(gm.is_finite() && gc.is_finite());
    }

    #[test]
    fn normal_quantile_inverts_normal_cdf() {
        // Φ⁻¹(Φ(x)) ≈ x across the central range and into the tails.
        for &x in &[-3.0_f64, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0] {
            let round = normal_quantile(normal_cdf(x));
            assert!((round - x).abs() < 1e-4, "Φ⁻¹(Φ({})) = {}", x, round);
        }
        // Known quantiles.
        assert!((normal_quantile(0.5)).abs() < 1e-9, "median is 0");
        assert!((normal_quantile(0.975) - 1.959964).abs() < 1e-4, "97.5% ≈ 1.96");
    }

    #[test]
    fn test_lgamma_known_values() {
        // lgamma(1) = 0, lgamma(2) = 0, lgamma(5) = log(24) = 3.178...
        assert!((lgamma(1.0) - 0.0).abs() < 1e-10);
        assert!((lgamma(2.0) - 0.0).abs() < 1e-10);
        assert!((lgamma(5.0) - 24.0_f64.ln()).abs() < 1e-10);
        assert!((lgamma(0.5) - (PI.sqrt().ln())).abs() < 1e-10);
    }

    #[test]
    fn test_negbin_logpmf_known_values() {
        // Reference: Python math.lgamma-based computation
        // negbin(10, mu=20, k=5) = -3.369870
        let ll = negbin_logpmf(10.0, 20.0, 5.0);
        assert!((ll - (-3.369870)).abs() < 1e-4,
            "negbin_logpmf(10, 20, 5) = {}, expected -3.370", ll);

        // negbin(0, mu=5, k=2): p = 2/7, ll = lgamma(2)-lgamma(1)-lgamma(2) + 2*ln(2/7)
        let ll = negbin_logpmf(0.0, 5.0, 2.0);
        let expected = 2.0 * (2.0_f64 / 7.0).ln();
        assert!((ll - expected).abs() < 1e-4,
            "negbin_logpmf(0, 5, 2) = {}, expected {}", ll, expected);
    }

    #[test]
    fn test_normal_logpdf_known() {
        // N(0, 1): log p(0) = -0.5*log(2π) = -0.9189
        let ll = normal_logpdf(0.0, 0.0, 1.0);
        assert!((ll - (-0.9189385)).abs() < 1e-5);

        // N(5, 2): log p(5) = -log(2) - 0.5*log(2π) = -1.612
        let ll = normal_logpdf(5.0, 5.0, 2.0);
        assert!((ll - (-1.612086)).abs() < 1e-4);
    }

    #[test]
    fn test_poisson_logpmf_known() {
        // poisson(5, lambda=3): 5*ln(3) - 3 - lgamma(6) = -2.2944
        let ll = poisson_logpmf(5.0, 3.0);
        assert!((ll - (-2.2944)).abs() < 1e-3,
            "poisson_logpmf(5, 3) = {}, expected -2.294", ll);
    }

    #[test]
    fn test_negbin_mu_zero_y_zero() {
        assert_eq!(negbin_logpmf(0.0, 0.0, 5.0), 0.0);
    }

    #[test]
    fn test_negbin_mu_zero_y_nonzero() {
        assert_eq!(negbin_logpmf(10.0, 0.0, 5.0), f64::NEG_INFINITY);
    }

    #[test]
    fn test_negbin_mu_zero_k_zero_y_zero() {
        // NegBin(μ=0, k=0) is ill-defined (Gamma(0,·) is degenerate), but for y=0 the
        // μ==0 branch short-circuits to 0. Document the contract so
        // callers know "no cases expected, none observed" is a
        // degeneracy-safe log-prob of 0 regardless of k.
        assert_eq!(negbin_logpmf(0.0, 0.0, 0.0), 0.0);
        // y > 0 with μ=0 is still impossible, k irrelevant.
        assert_eq!(negbin_logpmf(1.0, 0.0, 0.0), f64::NEG_INFINITY);
    }

    #[test]
    fn test_zi_negbin_reduces_to_negbin_at_pi_zero() {
        // pi = 0 must recover the plain NegBinomial exactly.
        for &(y, mu, k) in &[(0.0, 5.0, 2.0), (3.0, 5.0, 2.0), (10.0, 5.0, 2.0)] {
            let zi = zi_negbin_logpmf(y, mu, k, 0.0);
            let nb = negbin_logpmf(y, mu, k);
            assert!((zi - nb).abs() < 1e-12, "y={y}: zi={zi} nb={nb}");
        }
    }

    #[test]
    fn test_zi_negbin_mixture_math_and_normalization() {
        let (mu, k, pi) = (5.0, 2.0, 0.3);
        // P(Y=0) = pi + (1-pi)·f_NB(0).
        let f0 = negbin_logpmf(0.0, mu, k).exp();
        let expected0 = (pi + (1.0 - pi) * f0).ln();
        let got0 = zi_negbin_logpmf(0.0, mu, k, pi);
        assert!((got0 - expected0).abs() < 1e-12, "P(0): got {got0} expected {expected0}");
        // Negative control: zero-inflation must RAISE P(0) above the base NB —
        // catches a `pi` silently dropped from the zero branch.
        assert!(got0 > negbin_logpmf(0.0, mu, k), "zero-inflation must raise P(0)");
        // P(Y=2) = (1-pi)·f_NB(2): base shifted down by log(1-pi), and finite.
        let got2 = zi_negbin_logpmf(2.0, mu, k, pi);
        let expected2 = (1.0 - pi).ln() + negbin_logpmf(2.0, mu, k);
        assert!((got2 - expected2).abs() < 1e-12, "P(2): got {got2} expected {expected2}");
        assert!(got2.is_finite());
        // Boundary: pi = 1 puts all mass at 0.
        assert_eq!(zi_negbin_logpmf(0.0, mu, k, 1.0), 0.0);
        assert_eq!(zi_negbin_logpmf(1.0, mu, k, 1.0), f64::NEG_INFINITY);
        // The whole PMF must sum to 1 over a wide support — the strongest check
        // that the mixture is a proper distribution.
        let total: f64 = (0..200).map(|j| zi_negbin_logpmf(j as f64, mu, k, pi).exp()).sum();
        assert!((total - 1.0).abs() < 1e-6, "ZI-NB pmf must sum to 1; got {total}");
    }

    #[test]
    fn test_beta_binomial_known_values() {
        // BetaBinomial(k=5 | n=10, α=2, β=3).
        //   log C(10,5) = log 252 ≈ 5.5294
        //   log B(7, 8) = lgamma(7)+lgamma(8)-lgamma(15) ≈ -10.087
        //   log B(2, 3) = lgamma(2)+lgamma(3)-lgamma(5)   ≈ -2.485
        //   ll = 5.5294 - 10.087 + 2.485 ≈ -2.073
        let ll = beta_binomial_logpmf(5, 10, 2.0, 3.0);
        assert!((ll - (-2.072473)).abs() < 1e-5,
            "beta_binomial_logpmf(5, 10, 2, 3) = {}, expected -2.072", ll);

        // k > n is -inf.
        assert_eq!(beta_binomial_logpmf(11, 10, 2.0, 3.0), f64::NEG_INFINITY);
        // α <= 0 or β <= 0 is -inf.
        assert_eq!(beta_binomial_logpmf(5, 10, 0.0, 3.0), f64::NEG_INFINITY);
        assert_eq!(beta_binomial_logpmf(5, 10, 2.0, -1.0), f64::NEG_INFINITY);
    }

    #[test]
    fn test_normal_cdf_known() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-6);
        assert!((normal_cdf(1.96) - 0.975).abs() < 1e-3);
        assert!((normal_cdf(-1.96) - 0.025).abs() < 1e-3);
        assert!(normal_cdf(10.0) > 0.9999);
        assert!(normal_cdf(-10.0) < 0.0001);
    }

    #[test]
    fn test_discretized_normal_matches_scipy() {
        // Reference: scipy.stats.norm.cdf with He et al. variance formula
        // variance = rho * C * (1 - rho + psi^2 * rho * C)
        // rho=0.488, psi=0.116

        // y=100, C=200: mean=97.6, var=178.1 (trough — tight observation)
        assert!((discretized_normal_logpmf(100.0, 97.6, 178.1) - (-3.526643)).abs() < 1e-2,
            "y=100, C=200");

        // y=0, C=5: mean=2.4, var=1.3 (near-zero — very tight, tail of CDF)
        assert!((discretized_normal_logpmf(0.0, 2.4, 1.3) - (-3.074161)).abs() < 0.05,
            "y=0, C=5: got {}", discretized_normal_logpmf(0.0, 2.4, 1.3));

        // y=500, C=1000: mean=488.0, var=3454.3 (moderate incidence)
        assert!((discretized_normal_logpmf(500.0, 488.0, 3454.3) - (-5.013484)).abs() < 1e-2,
            "y=500, C=1000");

        // y=10, C=20: mean=9.8, var=6.3 (low count, binomial regime)
        assert!((discretized_normal_logpmf(10.0, 9.8, 6.3) - (-1.848681)).abs() < 1e-2,
            "y=10, C=20");

        // y=2000, C=4000: mean=1952.0, var=52270.9 (peak — loose observation)
        assert!((discretized_normal_logpmf(2000.0, 1952.0, 52270.9) - (-6.373076)).abs() < 1e-2,
            "y=2000, C=4000");
    }

    #[test]
    fn test_discretized_normal_zero_variance_matches_small_sd_limit() {
        let tiny_var = 1e-24; // sd = 1e-12
        // Hits and misses at mean = 0 and at non-zero means equal the sd = 1e-12 limit.
        for &(y, mean, is_hit) in &[
            (0.0, 0.0, true),
            (1.0, 0.0, false),
            (5.0, 0.0, false),
            (0.0, -2.3, true),
            (1.0, -2.3, false),
            (5.0, 5.0, true),
            (5.0, 5.2, true),
            (6.0, 5.2, false),
            (4.0, 5.2, false),
        ] {
            let at_zero = discretized_normal_logpmf(y, mean, 0.0);
            let at_tiny = discretized_normal_logpmf(y, mean, tiny_var);
            assert_eq!(
                at_zero,
                if is_hit { 0.0 } else { DEFAULT_TOL.ln() },
                "y={y}, mean={mean}: unexpected sd=0 score {at_zero}"
            );
            assert!(
                (at_zero - at_tiny).abs() < 1e-12,
                "y={y}, mean={mean}: sd=0 ({at_zero}) must match sd=1e-12 ({at_tiny})"
            );
        }

        // Half-integer means follow the deterministic rounding rule
        // `target = mean.round().max(0.0)` (half away from zero).
        assert_eq!(discretized_normal_logpmf(1.0, 0.5, 0.0), 0.0);
        assert_eq!(discretized_normal_logpmf(0.0, 0.5, 0.0), DEFAULT_TOL.ln());
        assert_eq!(discretized_normal_logpmf(3.0, 2.5, 0.0), 0.0);
        assert_eq!(discretized_normal_logpmf(2.0, 2.5, 0.0), DEFAULT_TOL.ln());
        // Non-finite mean at zero variance is still refused.
        assert_eq!(discretized_normal_logpmf(0.0, f64::INFINITY, 0.0), f64::NEG_INFINITY);
        assert_eq!(discretized_normal_logpmf(0.0, f64::NEG_INFINITY, 0.0), f64::NEG_INFINITY);
    }

    /// An invalid variance (NaN, negative, infinite) must NOT be floored into
    /// the domain or score finitely.
    #[test]
    fn gh645_invalid_variance_does_not_score_as_perfect_fit() {
        let (y, mean) = (5.0, 5.2);
        let valid = discretized_normal_logpmf(y, mean, 4.0);
        assert!(
            valid.is_finite() && valid < 0.0,
            "control: a valid variance must score finitely and below 0; got {valid}"
        );

        for bad in [f64::NAN, -4.0, f64::INFINITY, f64::NEG_INFINITY] {
            let ll = discretized_normal_logpmf(y, mean, bad);
            assert!(
                !ll.is_nan(),
                "variance {bad}: must be -inf, not NaN (NaN compares false against \
                 every threshold and propagates silently); got {ll}"
            );
            assert_eq!(ll, f64::NEG_INFINITY, "variance {bad}: expected NEG_INFINITY, got {ll}");
            assert!(
                ll < valid,
                "variance {bad} scored {ll}, which is not worse than the valid {valid}"
            );
        }

        // Negative control: the guard must not disturb a valid variance. Same
        // scipy anchor as `test_discretized_normal_matches_scipy`.
        assert!(
            (discretized_normal_logpmf(100.0, 97.6, 178.1) - (-3.526643)).abs() < 1e-2,
            "a valid variance must be unchanged by the domain guard"
        );
    }

    /// gh#645, gradient side. The value function is a constant `-inf` there, so
    /// the gradient of that floor is zero — the convention every other helper in
    /// this module already follows (`negbin_logpmf_grad`, `beta_logpdf_grad`,
    /// `beta_binomial_logpmf_grad`).
    ///
    /// Before the fix `variance.sqrt().max(1e-10)` swallowed the NaN the same
    /// way the value path did, and `dp_dvar / (2·variance)` then returned NaN
    /// for a NaN or zero variance: a NaN entering a NUTS momentum update.
    #[test]
    fn gh645_invalid_variance_gradient_is_the_floor_gradient() {
        for bad in [f64::NAN, -4.0, 0.0] {
            let (d_mu, d_var) = discretized_normal_logpmf_grad(5.0, 5.2, bad, DEFAULT_TOL);
            assert!(
                !d_mu.is_nan() && !d_var.is_nan(),
                "variance {bad}: gradient must not be NaN; got ({d_mu}, {d_var})"
            );
            assert_eq!(
                (d_mu, d_var),
                (0.0, 0.0),
                "variance {bad}: expected the -inf floor's zero gradient"
            );
        }
        // Negative control: a valid variance still yields a finite, non-zero
        // gradient — the guard must not zero out live gradients.
        let (d_mu, d_var) = discretized_normal_logpmf_grad(15.0, 12.0, 25.0, DEFAULT_TOL);
        assert!(
            d_mu.is_finite() && d_var.is_finite() && d_mu != 0.0 && d_var != 0.0,
            "control gradient at a valid variance: ({d_mu}, {d_var})"
        );
    }

    /// gh#645, continuous-normal sibling. `sigma <= 0.0` is false for NaN, so a
    /// NaN scale fell through to the arithmetic and returned a NaN log-density.
    /// Every domain violation in this module is `NEG_INFINITY` (negbin `k ≤ 0`,
    /// beta outside `(0,1)`, beta-binomial `α ≤ 0`); NaN is not a score.
    #[test]
    fn gh645_normal_logpdf_rejects_a_non_finite_scale() {
        for bad in [f64::NAN, 0.0, -2.0] {
            let ll = normal_logpdf(1.0, 0.0, bad);
            assert_eq!(ll, f64::NEG_INFINITY, "sd {bad}: expected NEG_INFINITY, got {ll}");
            assert_eq!(normal_logpdf_grad(1.0, 0.0, bad), (0.0, 0.0), "sd {bad} gradient");
        }
        // Negative control: N(0,1) at 0 is still -0.5·log(2π), with a live gradient.
        assert!((normal_logpdf(0.0, 0.0, 1.0) - (-0.9189385)).abs() < 1e-6);
        let (d_mu, d_sigma) = normal_logpdf_grad(3.5, 2.0, 1.5);
        assert!(d_mu.is_finite() && d_sigma.is_finite() && d_mu != 0.0);
    }

    #[test]
    fn test_binom_logpmf_known() {
        // Binom(5, 10, 0.3): lgamma-based = -2.2738
        let ll = binom_logpmf(5, 10, 0.3);
        assert!((ll - (-2.2738)).abs() < 1e-3,
            "binom_logpmf(5, 10, 0.3) = {}, expected -2.274", ll);
    }

    #[test]
    fn test_binom_logpmf_boundaries() {
        assert_eq!(binom_logpmf(0, 10, 0.0), 0.0);
        assert_eq!(binom_logpmf(5, 10, 0.0), f64::NEG_INFINITY);
        assert_eq!(binom_logpmf(10, 10, 1.0), 0.0);
        assert_eq!(binom_logpmf(5, 10, 1.0), f64::NEG_INFINITY);
        assert_eq!(binom_logpmf(11, 10, 0.5), f64::NEG_INFINITY);
        // Binom(0, 0, p) = 1 for any p (within floating point tolerance)
        assert!((binom_logpmf(0, 0, 0.5)).abs() < 1e-14);
    }

    #[test]
    fn test_digamma_known_values() {
        assert!((digamma(1.0) - (-0.5772156649)).abs() < 1e-9);
        assert!((digamma(2.0) - 0.4227843351).abs() < 1e-9);
        assert!((digamma(0.5) - (-1.9635100260)).abs() < 1e-9);
        assert!((digamma(10.0) - 2.2517525890).abs() < 1e-8);
    }

    #[test]
    fn test_digamma_recurrence() {
        for x in [0.5, 1.0, 2.5, 7.3, 15.0] {
            let lhs = digamma(x + 1.0);
            let rhs = digamma(x) + 1.0 / x;
            assert!((lhs - rhs).abs() < 1e-10,
                "recurrence failed at x={}: {} vs {}", x, lhs, rhs);
        }
    }

    #[test]
    fn test_log_gamma_density() {
        // Gamma(shape=2, scale=3): p(3|2,3) = 3*exp(-1)/9 = exp(-1)/3
        let ld = log_gamma_density(3.0, 2.0, 3.0);
        let expected = (-1.0_f64).exp() / 3.0;
        assert!((ld.exp() - expected).abs() < 1e-6);
    }

    /// gh#20 defense-in-depth: scipy-anchored VALUE check for the gamma
    /// multiplier-density formula. The PGAS σ² (process-noise) gradient
    /// test in `gradient_check_obs.rs` validates grad-vs-value consistency
    /// (FD of `log_gamma_density`); it canNOT catch a wrong *value* formula
    /// — a constant offset or a shape/scale swap differentiates correctly
    /// and the FD test stays green. This pins the value against scipy.
    ///
    /// `log_gamma_density(x, shape, scale)` is the standalone form of the
    /// gamma multiplier density. The PGAS substep at `pgas.rs:649` computes
    /// the same density inline for the overdispersion gamma `g`
    /// (`shape = dt/σ²`, `scale = σ²/dt`). The two forms are identical
    /// algebra today (verified by reading both at this commit), so pinning
    /// this helper's value pins the formula they share; this test does not,
    /// by itself, prevent the inline copy from drifting independently.
    ///
    /// Reference values:
    /// ```python
    /// from scipy.stats import gamma
    /// gamma.logpdf(x, a=shape, scale=scale)
    /// ```
    #[test]
    fn test_log_gamma_density_matches_scipy() {
        // (x, shape, scale, scipy gamma.logpdf)
        let cases: [(f64, f64, f64, f64); 4] = [
            (3.0, 2.0, 3.0, -2.09861229),
            (1.0, 0.5, 2.0, -1.41893853),
            (5.0, 4.0, 0.5, -4.19085701),
            (0.8, 2.5, 1.2, -1.74186876),
        ];
        for (x, shape, scale, ref_lp) in cases {
            let lp = log_gamma_density(x, shape, scale);
            assert!((lp - ref_lp).abs() <= 1e-6,
                "log_gamma_density({x}, {shape}, {scale}) = {lp}, scipy ref {ref_lp}");
        }
    }

    #[test]
    fn test_negbin_grad_vs_fd() {
        let (y, mu, k) = (5.0, 10.0, 3.0);
        let eps = 1e-6;
        let (d_mu, d_k) = negbin_logpmf_grad(y, mu, k);
        let fd_mu = (negbin_logpmf(y, mu + eps, k) - negbin_logpmf(y, mu - eps, k)) / (2.0 * eps);
        let fd_k = (negbin_logpmf(y, mu, k + eps) - negbin_logpmf(y, mu, k - eps)) / (2.0 * eps);
        assert!((d_mu - fd_mu).abs() < 1e-5, "d_mu: {} vs fd {}", d_mu, fd_mu);
        assert!((d_k - fd_k).abs() < 1e-5, "d_k: {} vs fd {}", d_k, fd_k);
    }

    #[test]
    fn test_normal_grad_vs_fd() {
        let (y, mu, sigma) = (3.5, 2.0, 1.5);
        let eps = 1e-6;
        let (d_mu, d_sigma) = normal_logpdf_grad(y, mu, sigma);
        let fd_mu = (normal_logpdf(y, mu + eps, sigma) - normal_logpdf(y, mu - eps, sigma)) / (2.0 * eps);
        let fd_sigma = (normal_logpdf(y, mu, sigma + eps) - normal_logpdf(y, mu, sigma - eps)) / (2.0 * eps);
        assert!((d_mu - fd_mu).abs() < 1e-5);
        assert!((d_sigma - fd_sigma).abs() < 1e-5);
    }

    #[test]
    fn test_discretized_normal_grad_vs_fd() {
        let (y, mu, var) = (15.0, 12.0, 25.0);
        let eps = 1e-5;
        let tol = 1e-17;
        let (d_mu, d_var) = discretized_normal_logpmf_grad(y, mu, var, tol);
        let fd_mu = (discretized_normal_logpmf_tol(y, mu + eps, var, tol)
                   - discretized_normal_logpmf_tol(y, mu - eps, var, tol)) / (2.0 * eps);
        let fd_var = (discretized_normal_logpmf_tol(y, mu, var + eps, tol)
                    - discretized_normal_logpmf_tol(y, mu, var - eps, tol)) / (2.0 * eps);
        assert!((d_mu - fd_mu).abs() / fd_mu.abs().max(1e-10) < 1e-3,
            "d_mu: {} vs fd {}", d_mu, fd_mu);
        assert!((d_var - fd_var).abs() / fd_var.abs().max(1e-10) < 1e-3,
            "d_var: {} vs fd {}", d_var, fd_var);
    }

    /// gh#76: tail FD points exercise the regime where a Φ-difference
    /// denominator collapses to numerical noise. The value and the gradient
    /// share the same erfc-stable `prob`, so FD-vs-analytic must agree to
    /// 1e-4 relative in the tails.
    ///
    /// μ = 50, σ² = 4 (σ = 2). Tail points at 3σ, 5σ, 8σ on the upper
    /// side; the lower-tail mirror is exercised by `_lower_tail` below.
    #[test]
    fn test_discretized_normal_grad_vs_fd_upper_tail_3sigma() {
        check_discretized_normal_grad_tail(50.0 + 3.0 * 2.0, 50.0, 4.0, 1e-4);
    }

    #[test]
    fn test_discretized_normal_grad_vs_fd_upper_tail_5sigma() {
        check_discretized_normal_grad_tail(50.0 + 5.0 * 2.0, 50.0, 4.0, 1e-4);
    }

    #[test]
    fn test_discretized_normal_grad_vs_fd_upper_tail_8sigma() {
        check_discretized_normal_grad_tail(50.0 + 8.0 * 2.0, 50.0, 4.0, 1e-4);
    }

    #[test]
    fn test_discretized_normal_grad_vs_fd_lower_tail_5sigma() {
        // y > 0 lower-tail branch (z_lo + z_hi < 0). μ large enough that
        // y = μ − 5σ is still positive (and rounds to a positive integer).
        check_discretized_normal_grad_tail(50.0 - 5.0 * 2.0, 50.0, 4.0, 1e-4);
    }

    fn check_discretized_normal_grad_tail(y: f64, mu: f64, var: f64, rel_tol: f64) {
        let tol = 1e-30;
        // FD step chosen relative to the parameter being varied, not the
        // value being observed.
        let eps_mu  = 1e-5 * mu.abs().max(1.0);
        let eps_var = 1e-5 * var.abs().max(1.0);

        let (d_mu, d_var) = discretized_normal_logpmf_grad(y, mu, var, tol);
        let fd_mu = (discretized_normal_logpmf_tol(y, mu + eps_mu, var, tol)
                   - discretized_normal_logpmf_tol(y, mu - eps_mu, var, tol)) / (2.0 * eps_mu);
        let fd_var = (discretized_normal_logpmf_tol(y, mu, var + eps_var, tol)
                    - discretized_normal_logpmf_tol(y, mu, var - eps_var, tol)) / (2.0 * eps_var);

        let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-10);
        let r_mu  = rel(d_mu, fd_mu);
        let r_var = rel(d_var, fd_var);
        eprintln!("[tail-grad] y={:.2}, μ={:.2}, σ²={:.2}", y, mu, var);
        eprintln!("  d/dμ:   analytic={:.6e}  fd={:.6e}  rel={:.2e}", d_mu, fd_mu, r_mu);
        eprintln!("  d/dσ²:  analytic={:.6e}  fd={:.6e}  rel={:.2e}", d_var, fd_var, r_var);
        assert!(r_mu  < rel_tol, "d/dμ at y={}: rel_err {:.2e} > tol {:.0e}",  y, r_mu,  rel_tol);
        assert!(r_var < rel_tol, "d/dσ² at y={}: rel_err {:.2e} > tol {:.0e}", y, r_var, rel_tol);
    }

    #[test]
    fn test_poisson_grad_vs_fd() {
        let (k, lambda) = (7.0, 5.0);
        let eps = 1e-6;
        let d = poisson_logpmf_grad(k, lambda);
        let fd = (poisson_logpmf(k, lambda + eps) - poisson_logpmf(k, lambda - eps)) / (2.0 * eps);
        assert!((d - fd).abs() < 1e-5);
    }

    /// EXTERNAL (absolute-correctness) validation of the BetaBinomial
    /// gradient helper against scipy. Reference values computed with:
    ///
    /// ```python
    /// from scipy.special import digamma
    /// def grad(n, k, a, b):
    ///     da = digamma(k+a) - digamma(a) - digamma(n+a+b) + digamma(a+b)
    ///     db = digamma(n-k+b) - digamma(b) - digamma(n+a+b) + digamma(a+b)
    ///     return da, db
    /// ```
    ///
    /// Each (∂α, ∂β) below was further cross-checked against a central
    /// finite difference of `scipy.stats.betabinom.logpmf(k, n, a, b)`
    /// (varying a, b) — analytic-vs-scipy-FD agreement was ≤ 1e-7 relative,
    /// so these constants pin the helper to scipy's PMF, not just to the
    /// digamma identity.
    #[test]
    fn test_beta_binomial_grad_matches_scipy() {
        // (n, k, alpha, beta, d_alpha, d_beta)
        let cases: [(f64, f64, f64, f64, f64, f64); 4] = [
            (20.0,  7.0, 2.0, 3.0,  0.02523230,  0.12560415),
            (50.0,  5.0, 0.8, 4.0,  0.10049902,  0.09177322),
            (10.0,  9.0, 5.0, 1.5,  0.11696038, -0.31317337),
            (100.0, 50.0, 2.0, 2.0, 0.13535535,  0.13535535),
        ];
        for (n, k, alpha, beta, ref_da, ref_db) in cases {
            let (da, db) = beta_binomial_logpmf_grad(k, n, alpha, beta);
            assert!((da - ref_da).abs() <= 1e-7,
                "d_alpha(n={n}, k={k}, α={alpha}, β={beta}) = {da}, scipy ref {ref_da}");
            assert!((db - ref_db).abs() <= 1e-7,
                "d_beta(n={n}, k={k}, α={alpha}, β={beta}) = {db}, scipy ref {ref_db}");
        }
    }

    /// INTERNAL (self-consistency) check: the analytic helper matches a
    /// central finite difference of `beta_binomial_logpmf`, confirming the
    /// gradient differentiates the *implemented* value function (the unit
    /// uses integer n/k via u64; FD over α, β with k, n held fixed).
    #[test]
    fn test_beta_binomial_grad_vs_fd() {
        let eps = 1e-6;
        for &(n, k, alpha, beta) in &[
            (20u64, 7u64, 2.0, 3.0),
            (50, 5, 0.8, 4.0),
            (10, 9, 5.0, 1.5),
        ] {
            let (d_a, d_b) = beta_binomial_logpmf_grad(k as f64, n as f64, alpha, beta);
            let fd_a = (beta_binomial_logpmf(k, n, alpha + eps, beta)
                      - beta_binomial_logpmf(k, n, alpha - eps, beta)) / (2.0 * eps);
            let fd_b = (beta_binomial_logpmf(k, n, alpha, beta + eps)
                      - beta_binomial_logpmf(k, n, alpha, beta - eps)) / (2.0 * eps);
            assert!((d_a - fd_a).abs() < 1e-5, "d_alpha: {d_a} vs fd {fd_a}");
            assert!((d_b - fd_b).abs() < 1e-5, "d_beta: {d_b} vs fd {fd_b}");
        }
    }

    /// Out-of-domain returns (0, 0) — the gradient of the constant -inf
    /// floor that `beta_binomial_logpmf` produces there.
    #[test]
    fn test_beta_binomial_grad_out_of_domain() {
        assert_eq!(beta_binomial_logpmf_grad(5.0, 10.0, 0.0, 3.0), (0.0, 0.0)); // boundary k > 0
        assert_eq!(beta_binomial_logpmf_grad(5.0, 10.0, 3.0, 0.0), (0.0, 0.0)); // boundary k < n
        assert_eq!(beta_binomial_logpmf_grad(0.0, 10.0, 0.0, 0.0), (0.0, 0.0)); // (0, 0)
        assert_eq!(beta_binomial_logpmf_grad(5.0, 10.0, 2.0, -1.0), (0.0, 0.0)); // β < 0
        assert_eq!(beta_binomial_logpmf_grad(0.0, 10.0, f64::INFINITY, 3.0), (0.0, 0.0)); // inf
        assert_eq!(beta_binomial_logpmf_grad(11.0, 10.0, 2.0, 3.0), (0.0, 0.0)); // k > n
    }

    /// gh#1456: exact one-sided boundary point-mass limits at `alpha = 0, beta > 0`
    /// (`mean = 0`) and `alpha > 0, beta = 0` (`mean = 1`), plus right-hand
    /// finite-difference gradient verification.
    #[test]
    fn test_beta_binomial_boundary_limits_and_grad() {
        // Point mass at k = 0 when alpha = 0, beta > 0 finite.
        assert_eq!(beta_binomial_logpmf(0, 10, 0.0, 5.0), 0.0);
        assert_eq!(beta_binomial_logpmf(1, 10, 0.0, 5.0), f64::NEG_INFINITY);
        assert_eq!(beta_binomial_logpmf(10, 10, 0.0, 5.0), f64::NEG_INFINITY);

        // Point mass at k = n when alpha > 0 finite, beta = 0.
        assert_eq!(beta_binomial_logpmf(10, 10, 5.0, 0.0), 0.0);
        assert_eq!(beta_binomial_logpmf(9, 10, 5.0, 0.0), f64::NEG_INFINITY);
        assert_eq!(beta_binomial_logpmf(0, 10, 5.0, 0.0), f64::NEG_INFINITY);

        // Both zero (concentration = 0), negative, and infinite shapes remain -inf.
        assert_eq!(beta_binomial_logpmf(0, 10, 0.0, 0.0), f64::NEG_INFINITY);
        assert_eq!(beta_binomial_logpmf(10, 10, 0.0, 0.0), f64::NEG_INFINITY);
        assert_eq!(beta_binomial_logpmf(0, 10, -1e-6, 5.0), f64::NEG_INFINITY);
        assert_eq!(beta_binomial_logpmf(10, 10, 5.0, -1e-6), f64::NEG_INFINITY);
        assert_eq!(beta_binomial_logpmf(0, 10, 0.0, f64::INFINITY), f64::NEG_INFINITY);
        assert_eq!(beta_binomial_logpmf(10, 10, f64::INFINITY, 0.0), f64::NEG_INFINITY);
        assert_eq!(beta_binomial_logpmf(5, 10, f64::INFINITY, 3.0), f64::NEG_INFINITY);

        // Right-hand FD gradient at (alpha = 0+, beta, k = 0) and (alpha, beta = 0+, k = n).
        let h = 1e-7;
        for &(n, phi) in &[(1u64, 2.5_f64), (10, 5.0), (40, 15.0)] {
            let (da0, db0) = beta_binomial_logpmf_grad(0.0, n as f64, 0.0, phi);
            let fd_a0 = (beta_binomial_logpmf(0, n, h, phi) - beta_binomial_logpmf(0, n, 0.0, phi)) / h;
            let fd_b0 = (beta_binomial_logpmf(0, n, 0.0, phi + h) - beta_binomial_logpmf(0, n, 0.0, phi)) / h;
            assert!((da0 - fd_a0).abs() < 1e-5, "n={n}, phi={phi}: da0={da0} vs fd={fd_a0}");
            assert_eq!(db0, 0.0);
            assert_eq!(fd_b0, 0.0);

            let (da1, db1) = beta_binomial_logpmf_grad(n as f64, n as f64, phi, 0.0);
            let fd_a1 = (beta_binomial_logpmf(n, n, phi + h, 0.0) - beta_binomial_logpmf(n, n, phi, 0.0)) / h;
            let fd_b1 = (beta_binomial_logpmf(n, n, phi, h) - beta_binomial_logpmf(n, n, phi, 0.0)) / h;
            assert_eq!(da1, 0.0);
            assert_eq!(fd_a1, 0.0);
            assert!((db1 - fd_b1).abs() < 1e-5, "n={n}, phi={phi}: db1={db1} vs fd={fd_b1}");
        }
    }
}

#[cfg(test)]
mod nan_parameter_guards {
    use super::*;

    /// A NaN likelihood parameter must score `-inf`, never `NaN`.
    ///
    /// gh#645 established the rule and fixed it for `normal`: a domain guard
    /// written `x <= 0.0` is FALSE for a NaN, so a NaN argument walks past it
    /// into `ln`/`lgamma` and the log-likelihood comes back NaN. A NaN
    /// propagates through `log_sum_exp` and poisons the whole filter, where
    /// `-inf` merely kills the particle that produced it.
    ///
    /// The fix landed for `normal` only. This pins the rest of the family.
    /// Reachable from ordinary models: an observation mean written
    /// `k * projected / denom` is NaN wherever `denom` is 0, which surveillance
    /// data carries whenever no tests were run that day.
    #[test]
    fn a_nan_parameter_scores_neg_infinity_not_nan() {
        let nan = f64::NAN;
        let cases: Vec<(&str, f64)> = vec![
            ("negbin_logpmf(mean = NaN)",        negbin_logpmf(3.0, nan, 2.0)),
            ("negbin_logpmf(r = NaN)",           negbin_logpmf(3.0, 5.0, nan)),
            ("poisson_logpmf(rate = NaN)",       poisson_logpmf(3.0, nan)),
            ("binom_logpmf(p = NaN)",            binom_logpmf(2, 10, nan)),
            ("beta_binomial_logpmf(alpha = NaN)", beta_binomial_logpmf(2, 10, nan, 2.5)),
            ("beta_binomial_logpmf(beta = NaN)",  beta_binomial_logpmf(2, 10, 2.5, nan)),
            ("beta_logpdf(x = NaN)",             beta_logpdf(nan, 0.5, 10.0)),
            ("beta_logpdf(mean = NaN)",          beta_logpdf(0.3, nan, 10.0)),
            ("beta_logpdf(concentration = NaN)", beta_logpdf(0.3, 0.5, nan)),
            // The mixture must not inherit a -inf base as a finite ln(pi).
            ("zi_negbin_logpmf(mu = NaN, y = 0)", zi_negbin_logpmf(0.0, nan, 2.0, 0.3)),
            ("zi_negbin_logpmf(k = NaN, y = 0)",  zi_negbin_logpmf(0.0, 5.0, nan, 0.3)),
            ("zi_negbin_logpmf(mu = NaN, y > 0)", zi_negbin_logpmf(3.0, nan, 2.0, 0.3)),
            // gh#645 guarded the scale; the location was left open.
            ("normal_logpdf(mu = NaN)",           normal_logpdf(3.0, nan, 1.0)),
            // `p.max(tol)` launders a NaN mean into a finite ln(tol).
            ("discretized_normal_logpmf(mu=NaN)", discretized_normal_logpmf(5.0, nan, 4.0)),
            ("poisson_logpmf_grad(rate = NaN)",   poisson_logpmf_grad(3.0, nan)),
        ];
        let grads: Vec<(&str, (f64, f64))> = vec![
            ("negbin_logpmf_grad(mean = NaN)",  negbin_logpmf_grad(3.0, nan, 2.0)),
            ("negbin_logpmf_grad(r = NaN)",     negbin_logpmf_grad(3.0, 5.0, nan)),
            ("beta_binomial_logpmf_grad(a=NaN)", beta_binomial_logpmf_grad(2.0, 10.0, nan, 2.5)),
            ("beta_logpdf_grad(mean = NaN)",    beta_logpdf_grad(0.3, nan, 10.0)),
            ("discretized_normal_logpmf_grad(mu=NaN)", discretized_normal_logpmf_grad(5.0, nan, 4.0, 1e-30)),
            ("beta_binomial_logpmf_grad(k=NaN)", beta_binomial_logpmf_grad(nan, 10.0, 2.5, 2.5)),
        ];
        let zi_g = zi_negbin_logpmf_grad(0.0, nan, 2.0, 0.3);
        let grads = { let mut g = grads; g.push(("zi_negbin_logpmf_grad(mu=NaN) d_mu/d_k", (zi_g.0, zi_g.1)));
                      g.push(("zi_negbin_logpmf_grad(mu=NaN) d_pi", (zi_g.2, 0.0))); g };
        let mut cases = cases;
        cases.extend(grads.iter().flat_map(|(n, (a, b))| {
            [(*n, *a), (*n, *b)]
        }));
        // Assert the FLOOR, not merely "not NaN". gh#645's lesson is that the
        // dangerous outcome is an invalid region scoring FINITELY: a NaN is
        // loud, a plausible number is not. `beta_logpdf_grad`'s pair is the
        // zero-gradient floor; every value kernel here is -inf.
        let bad: Vec<String> = cases.iter()
            .filter(|(name, v)| {
                if name.contains("_grad") { *v != 0.0 } else { *v != f64::NEG_INFINITY }
            })
            .map(|(name, v)| format!("{name} = {v}"))
            .collect();
        assert!(
            bad.is_empty(),
            "a NaN parameter must score the -inf floor (gradient: 0.0). These did \
             not — a NaN poisons every downstream sum, and a FINITE score is worse \
             still, since it is indistinguishable from a real fit:\n  {}",
            bad.join("\n  ")
        );
    }
}

#[cfg(test)]
mod zero_denominator {
    use super::*;

    /// A zero denominator is a well-defined observation, not a malformed row.
    ///
    /// `n = 0` means no one was examined that day — a fact about the
    /// surveillance system, which surveillance data carries routinely
    /// (weekends, stockouts, a lab that did not run). With zero trials there is
    /// exactly one possible outcome, so the pmf is exactly 1 and the
    /// log-likelihood exactly 0, for EVERY parameter value: `C(0,0) = 1` and
    /// `B(a,b)/B(a,b) = 1`.
    ///
    /// Stan agrees. `beta_binomial_lpmf`'s `check_nonnegative` admits zero, and
    /// measured on CmdStan 2.39.0, `beta_binomial_lpmf(0 | N=0, ...)` returns 0
    /// across the parameter range while `(1 | N=0)` returns `-inf`.
    ///
    /// The short-circuit must come FIRST, before the shape parameters are read.
    /// A model that writes its mean as `k * projected / denom` has a NaN mean
    /// exactly where `denom` is 0, and since gh#810 a NaN shape correctly
    /// scores `-inf` — so a check placed after the NaN guard would score these
    /// rows impossible. Reading the shapes at all is wrong here: the outcome is
    /// certain, so they cancel.
    #[test]
    fn zero_trials_score_zero_whatever_the_parameters() {
        let nan = f64::NAN;
        let cases: Vec<(&str, f64, f64)> = vec![
            ("beta_binomial k=0 n=0 mean=.01 conc=5",  beta_binomial_logpmf(0, 0, 0.05, 4.95), 0.0),
            ("beta_binomial k=0 n=0 mean=.50 conc=500", beta_binomial_logpmf(0, 0, 250.0, 250.0), 0.0),
            ("beta_binomial k=0 n=0 mean=.99 conc=5",  beta_binomial_logpmf(0, 0, 4.95, 0.05), 0.0),
            // The motivating case: mean = 0.96 * projected / tests_covered is
            // NaN at tests_covered = 0, and must not turn a certain outcome
            // into an impossible one.
            ("beta_binomial k=0 n=0 shapes=NaN",       beta_binomial_logpmf(0, 0, nan, nan), 0.0),
            ("binomial     k=0 n=0 p=0.3",             binom_logpmf(0, 0, 0.3), 0.0),
            ("binomial     k=0 n=0 p=NaN",             binom_logpmf(0, 0, nan), 0.0),
            // Still impossible: no trials cannot yield a success.
            ("beta_binomial k=1 n=0",  beta_binomial_logpmf(1, 0, 2.5, 2.5), f64::NEG_INFINITY),
            ("binomial     k=1 n=0",   binom_logpmf(1, 0, 0.3),              f64::NEG_INFINITY),
        ];
        let bad: Vec<String> = cases.iter()
            .filter(|(_, got, want)| got != want)
            .map(|(n, got, want)| format!("{n}: got {got}, want {want}"))
            .collect();
        assert!(bad.is_empty(), "zero-trial scoring is wrong:\n  {}", bad.join("\n  "));
    }
}
