//! Prior distributions for Bayesian inference.
//!
//! The density math lives in **one** place: [`Density::log_density_env`],
//! generic over how each distribution parameter is sourced (`ResolveArg`).
//! A [`Prior`] is that density plus a one-bit capability tag:
//!
//! - [`Prior::Fixed`] — parameters are constants known at config time; the
//!   density evaluates without an environment.
//! - [`Prior::Hierarchical`] — one or more parameters are expressions over
//!   *other* parameters (hyperparents), resolved against the current
//!   parameter values at each evaluation.
//!
//! The tag is the marker the inference stack branches on: PGAS refuses
//! hierarchical leaves, whose NUTS gradient is not implemented, and PMMH
//! builds a [`ParamEnv`] only when a hierarchical prior is present. It
//! carries **no** density math of its own; both variants evaluate the one
//! formula in `Density`, so a hierarchical leaf and an equivalent fixed prior
//! score every θ identically.
//!
//! # Parameterization conventions
//!
//! - `log_normal(mu, sigma)` (→ `TransformedNormal`): mu and sigma on the
//!   **log scale**. `log(X) ~ Normal(mu, sigma)`. Median of X is `exp(mu)`.
//! - `half_normal(sigma)`: sigma is the SD of the underlying (unfolded) normal.
//! - `gamma(shape, rate)`: rate parameterization. `E[X] = shape/rate`.
//! - `exponential(rate)`: `E[X] = 1/rate`.
//! - `beta(alpha, beta)`: shape parameters on [0, 1].
//! - `normal(mean, sd)`: natural scale.
//! - `uniform(lower, upper)`: uniform density on [lower, upper].

use crate::inference::hierarchical::{eval_prior_arg, ParamEnv};
use crate::inference::obs_loglik::{lgamma, normal_cdf};

/// 0.5 · ln(2π), used in Gaussian log-densities.
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

/// How a distribution parameter is supplied.
///
/// `Const` is a parameter known at config time; `Expr` is an expression over
/// hyperparameters resolved against a [`ParamEnv`] at each evaluation. Used by
/// hierarchical priors; fixed priors use plain `f64` parameters.
#[derive(Clone, Debug)]
pub enum ParamArg {
    /// A constant parameter value.
    Const(f64),
    /// An expression over hyperparameters, resolved against the env.
    Expr(ir::expr::Expr),
}

/// A distribution parameter resolvable to an `f64`. It lets [`Density`]'s
/// formula be written once, generic over its parameter source:
/// `f64` for fixed priors (identity — ignores the env) and [`ParamArg`] for
/// hierarchical priors (`Expr` resolves against the env).
pub trait ResolveArg {
    /// Resolve to a concrete value against `env`. May return a non-finite
    /// value (e.g. an unbound hyperparent → `NaN`); the density formula's
    /// finiteness guards collapse those to `-∞`.
    fn resolve<E: ParamEnv>(&self, env: &E) -> f64;
}

impl ResolveArg for f64 {
    #[inline]
    fn resolve<E: ParamEnv>(&self, _env: &E) -> f64 {
        *self
    }
}

impl ResolveArg for ParamArg {
    #[inline]
    fn resolve<E: ParamEnv>(&self, env: &E) -> f64 {
        match self {
            ParamArg::Const(c) => *c,
            ParamArg::Expr(e) => eval_prior_arg(e, env),
        }
    }
}

/// The point at which a prior is evaluated: θ, and the logarithms of θ and
/// of 1 − θ that the log-family densities take, each with its derivative in
/// the sampler's coordinate z.
///
/// A sampler builds it with [`crate::inference::types::EstimatedParam::prior_point`],
/// which computes the logarithms from z, so they stay exact where θ itself
/// rounds to an end of the domain. [`PriorPoint::natural`] builds one from θ
/// alone, for a caller that holds no coordinate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriorPoint {
    pub theta: f64,
    /// ln θ; NaN where θ < 0.
    pub ln_theta: f64,
    /// ln(1 − θ); NaN where θ > 1.
    pub ln_one_minus: f64,
    /// d ln θ / dz, for the NUTS gradient.
    pub d_ln_theta_dz: f64,
    /// d ln(1 − θ) / dz.
    pub d_ln_one_minus_dz: f64,
}

impl PriorPoint {
    /// The point at θ with its logarithms taken from θ, and no coordinate:
    /// the derivatives are NaN. For a density evaluated on the natural scale
    /// only (diagnostics, start checks, tests); a sampler uses
    /// `EstimatedParam::prior_point`.
    pub fn natural(theta: f64) -> Self {
        PriorPoint {
            theta,
            ln_theta: theta.ln(),
            ln_one_minus: (1.0 - theta).ln(),
            d_ln_theta_dz: f64::NAN,
            d_ln_one_minus_dz: f64::NAN,
        }
    }

    /// The point at `theta` with natural-scale derivatives (`d/dθ`), used to
    /// obtain the model-scale prior gradient `∂ log p(θ) / ∂θ` before pulling
    /// back through a joint reparameterization plan.
    pub fn natural_with_derivs(theta: f64) -> Self {
        PriorPoint {
            theta,
            ln_theta: theta.ln(),
            ln_one_minus: (1.0 - theta).ln(),
            d_ln_theta_dz: 1.0 / theta,
            d_ln_one_minus_dz: -1.0 / (1.0 - theta),
        }
    }
}

/// Distribution families, and the only implementation of prior
/// log-densities ([`Density::log_density_env`]). Generic over the parameter
/// source `P` (`f64` for fixed priors, [`ParamArg`] for hierarchical ones).
#[derive(Clone, Debug)]
pub enum Density<P> {
    /// Flat (improper) prior — log-density 0 everywhere within transform bounds.
    Flat,
    /// Uniform(lower, upper) on the natural scale. Flat within bounds, -inf outside.
    Uniform { lower: P, upper: P },
    /// Normal(mean, sd) on the natural scale.
    Normal { mean: P, sd: P },
    /// Log-normal: Normal(mean, sd) on ln θ (the IR's `log_normal`).
    TransformedNormal { mean: P, sd: P },
    /// Half-Normal(sigma): folded normal supported on [0, inf).
    HalfNormal { sigma: P },
    /// Beta(alpha, beta) on [0, 1]. For probability parameters.
    Beta { alpha: P, beta: P },
    /// Gamma(shape, rate). Supported on (0, inf).
    Gamma { shape: P, rate: P },
    /// Exponential(rate). Supported on [0, inf).
    Exponential { rate: P },
    /// Log-Uniform(lower, upper): uniform on the log scale, supported on
    /// [lower, upper] with `lower, upper > 0`.
    LogUniform { lower: P, upper: P },
    /// Normal(mean, sd) truncated to [lower, upper]. Natural-scale density.
    TruncatedNormal { mean: P, sd: P, lower: P, upper: P },
}

impl<P> Density<P> {
    /// Distribution-family name for diagnostics and transform-compat errors.
    /// Matches the IR `HierarchicalKind::as_str` / `PriorDist` names.
    pub fn kind_str(&self) -> &'static str {
        match self {
            Density::Flat => "flat",
            Density::Uniform { .. } => "uniform",
            Density::Normal { .. } => "normal",
            Density::TransformedNormal { .. } => "log_normal",
            Density::HalfNormal { .. } => "half_normal",
            Density::Beta { .. } => "beta",
            Density::Gamma { .. } => "gamma",
            Density::Exponential { .. } => "exponential",
            Density::LogUniform { .. } => "log_uniform",
            Density::TruncatedNormal { .. } => "truncated_normal",
        }
    }
}

/// The closed interval a density's family puts its mass on, with an end
/// that is an expression over hyperparameters taken at the family's widest.
/// The support rule (`docs/dev/proposals/2026-10-29-support-keyed-transforms.md`
/// §6): an estimated parameter's effective domain must lie within it, or the
/// density is zero inside the domain.
fn family_support<P: ResolveArg>(d: &Density<P>) -> (f64, f64) {
    const LINE: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);
    let konst = |p: &P| -> Option<f64> {
        let v = p.resolve(&());
        v.is_finite().then_some(v)
    };
    match d {
        Density::Flat | Density::Normal { .. } => LINE,
        Density::TransformedNormal { .. } | Density::HalfNormal { .. }
        | Density::Gamma { .. } | Density::Exponential { .. } => (0.0, f64::INFINITY),
        Density::Beta { .. } => (0.0, 1.0),
        Density::LogUniform { lower, upper } => (
            konst(lower).unwrap_or(0.0), konst(upper).unwrap_or(f64::INFINITY)),
        Density::Uniform { lower, upper } | Density::TruncatedNormal { lower, upper, .. } => (
            konst(lower).unwrap_or(f64::NEG_INFINITY), konst(upper).unwrap_or(f64::INFINITY)),
    }
}

impl<P: ResolveArg> Density<P> {
    /// Log-density on the **natural** scale, `log p(θ)`, at `at`, resolving
    /// any expression-valued parameters against `env` (constant `f64`
    /// parameters ignore it).
    ///
    /// `TransformedNormal` (the `log_normal` family) reads `at.ln_theta`, and
    /// returns the natural-scale density `log N(ln θ; μ, σ) − ln θ`, so a
    /// caller adding the transform's `log_jacobian(z)` recovers the z-scale
    /// density without double-counting it.
    ///
    /// Degenerate resolved parameters (non-finite, σ ≤ 0, lower ≥ upper) and
    /// any non-finite formula result collapse to `-∞` rather than propagating
    /// `NaN` — defence-in-depth for hierarchical priors whose hyperparents may
    /// resolve to invalid values at some sampler states.
    pub fn log_density_env<E: ParamEnv>(&self, at: &PriorPoint, env: &E) -> f64 {
        let natural = at.theta;
        // Collapse a NaN / non-finite formula result to -inf (NaN isolation).
        let finite = |v: f64| if v.is_finite() { v } else { f64::NEG_INFINITY };
        match self {
            Density::Flat => 0.0,
            Density::Uniform { lower, upper } => {
                let (lo, hi) = (lower.resolve(env), upper.resolve(env));
                if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                    return f64::NEG_INFINITY;
                }
                if natural < lo || natural > hi {
                    f64::NEG_INFINITY
                } else {
                    -((hi - lo).ln())
                }
            }
            Density::Normal { mean, sd } => {
                let (mu, s) = (mean.resolve(env), sd.resolve(env));
                if !mu.is_finite() || !s.is_finite() || s <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                // Full normal log-density: -0.5 ln(2π) - ln(σ) - 0.5 z²
                let z = (natural - mu) / s;
                finite(-HALF_LN_2PI - s.ln() - 0.5 * z * z)
            }
            Density::TransformedNormal { mean, sd } => {
                // Log-normal on natural scale:
                //   log p(θ) = log N(log θ; μ, σ) − log θ,
                // read from `at.ln_theta`, which the transform computes from
                // z, so it stays exact where θ itself rounds to 0.
                let (mu, s) = (mean.resolve(env), sd.resolve(env));
                if !mu.is_finite() || !s.is_finite() || s <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                if !at.ln_theta.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let ln_theta = at.ln_theta;
                let z_score = (ln_theta - mu) / s;
                finite(-ln_theta - HALF_LN_2PI - s.ln() - 0.5 * z_score * z_score)
            }
            Density::HalfNormal { sigma } => {
                let sg = sigma.resolve(env);
                if !sg.is_finite() || sg <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                if natural < 0.0 {
                    return f64::NEG_INFINITY;
                }
                // log(2/(σ√(2π))) − 0.5 z² = ln 2 − ln σ − 0.5 ln(2π) − 0.5 z²
                let z = natural / sg;
                finite(std::f64::consts::LN_2 - sg.ln() - HALF_LN_2PI - 0.5 * z * z)
            }
            Density::Beta { alpha, beta } => {
                let (a, b) = (alpha.resolve(env), beta.resolve(env));
                if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                // ln θ and ln(1 − θ) from the point, exact in z near either end.
                if !at.ln_theta.is_finite() || !at.ln_one_minus.is_finite() {
                    return f64::NEG_INFINITY;
                }
                finite(
                    (a - 1.0) * at.ln_theta + (b - 1.0) * at.ln_one_minus
                        - (lgamma(a) + lgamma(b) - lgamma(a + b)),
                )
            }
            Density::Gamma { shape, rate } => {
                let (k, r) = (shape.resolve(env), rate.resolve(env));
                if !k.is_finite() || !r.is_finite() || k <= 0.0 || r <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                if !at.ln_theta.is_finite() {
                    return f64::NEG_INFINITY;
                }
                // log Gamma(x; k, r) = k·ln r + (k−1)·ln x − r·x − lgamma(k)
                finite(k * r.ln() + (k - 1.0) * at.ln_theta - r * natural - lgamma(k))
            }
            Density::Exponential { rate } => {
                let r = rate.resolve(env);
                if !r.is_finite() || r <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                if natural < 0.0 {
                    return f64::NEG_INFINITY;
                }
                finite(r.ln() - r * natural)
            }
            Density::LogUniform { lower, upper } => {
                // Natural-scale density 1/(θ·(ln U − ln L)) on [L, U]:
                //   log p(θ) = −ln θ − ln(ln U − ln L),
                // with ln θ read from the point.
                let (lo, hi) = (lower.resolve(env), upper.resolve(env));
                if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || hi <= lo {
                    return f64::NEG_INFINITY;
                }
                if natural < lo || natural > hi || !at.ln_theta.is_finite() {
                    return f64::NEG_INFINITY;
                }
                finite(-at.ln_theta - (hi.ln() - lo.ln()).ln())
            }
            Density::TruncatedNormal { mean, sd, lower, upper } => {
                // Truncated normal on the natural scale:
                //   log p(θ) = log N(θ; μ, σ) − log Z,   θ ∈ [L, U]
                //   Z = Φ((U−μ)/σ) − Φ((L−μ)/σ)   (constant in θ).
                let (mu, s, lo, hi) =
                    (mean.resolve(env), sd.resolve(env), lower.resolve(env), upper.resolve(env));
                if !mu.is_finite() || !s.is_finite() || !lo.is_finite() || !hi.is_finite()
                    || s <= 0.0 || lo >= hi
                {
                    return f64::NEG_INFINITY;
                }
                if natural < lo || natural > hi {
                    return f64::NEG_INFINITY;
                }
                let z = (natural - mu) / s;
                let log_z = (normal_cdf((hi - mu) / s) - normal_cdf((lo - mu) / s)).ln();
                finite(-HALF_LN_2PI - s.ln() - 0.5 * z * z - log_z)
            }
        }
    }
}

/// Prior distribution for one estimated parameter: a [`Density`] plus a
/// one-bit capability tag. See the module docs.
#[derive(Clone, Debug)]
pub enum Prior {
    /// Constant-parameter prior; evaluates without an environment.
    Fixed(Density<f64>),
    /// Hierarchical prior; parameters are expressions over hyperparents,
    /// resolved against a [`ParamEnv`]. The inference stack branches on this
    /// variant (NUTS-gradient eligibility, env construction, chain-init).
    Hierarchical(Density<ParamArg>),
}

impl Prior {
    /// Log-density on the natural scale at `at` **without** an environment.
    /// Fixed priors evaluate directly; a hierarchical prior's hyperparent
    /// references resolve to `NaN` → `-∞` (the documented env-free fallback).
    /// Callers with hyperparameter values use [`Prior::log_density_env`].
    pub fn log_density(&self, at: &PriorPoint) -> f64 {
        self.log_density_env(at, &())
    }

    /// Env-aware log-density on the natural scale. For fixed priors the env is
    /// ignored; for hierarchical priors it resolves the hyperparent references.
    pub fn log_density_env<E: ParamEnv>(&self, at: &PriorPoint, env: &E) -> f64 {
        match self {
            Prior::Fixed(d) => d.log_density_env(at, env),
            Prior::Hierarchical(d) => d.log_density_env(at, env),
        }
    }

    /// Prior log-density *and* its gradient in the sampler's coordinate z, at
    /// `at`, where `dtheta_dz` is the transform's dθ/dz there.
    ///
    /// PGAS's NUTS target takes its prior term from this function. A
    /// hierarchical prior returns `(−∞, 0)`: its NUTS gradient needs an
    /// environment this signature does not carry, and `run_pgas` refuses
    /// hierarchical priors up front, so the arm is defensive.
    pub fn log_density_and_grad_z(&self, at: &PriorPoint, dtheta_dz: f64) -> (f64, f64) {
        let lp = self.log_density(at);
        let theta = at.theta;
        let density = match self {
            Prior::Hierarchical(_) => return (f64::NEG_INFINITY, 0.0),
            Prior::Fixed(d) => d,
        };
        let dlp_dz = match density {
            Density::Flat => 0.0,
            Density::Uniform { lower, upper } => {
                if theta < *lower || theta > *upper { return (lp, 0.0); }
                0.0 // flat density → zero gradient inside support
            }
            Density::Normal { mean, sd } => {
                let dlp_dtheta = -(theta - mean) / (sd * sd);
                dlp_dtheta * dtheta_dz
            }
            Density::TransformedNormal { mean, sd } => {
                // d/dz of the natural-scale log-normal density
                // −ln θ − ½((ln θ − μ)/σ)²: d ln θ/dz · (−(ln θ − μ)/σ² − 1).
                // Under Log, d ln θ/dz = 1, giving −(z−μ)/σ² − 1; the caller
                // adds jacobian_grad = +1, recovering d/dz log N(z) =
                // −(z−μ)/σ². Without the −1 the NUTS gradient for log_normal
                // priors is off by +1, which a finite-difference gradient test
                // with a flat prior does not detect.
                if !at.ln_theta.is_finite() { return (lp, 0.0); }
                (-(at.ln_theta - mean) / (sd * sd) - 1.0) * at.d_ln_theta_dz
            }
            Density::HalfNormal { sigma } => {
                if theta < 0.0 { return (lp, 0.0); }
                let dlp_dtheta = -theta / (sigma * sigma);
                dlp_dtheta * dtheta_dz
            }
            Density::Beta { alpha, beta } => {
                if !at.ln_theta.is_finite() || !at.ln_one_minus.is_finite() { return (lp, 0.0); }
                (alpha - 1.0) * at.d_ln_theta_dz + (beta - 1.0) * at.d_ln_one_minus_dz
            }
            Density::Gamma { shape, rate } => {
                if !at.ln_theta.is_finite() { return (lp, 0.0); }
                (shape - 1.0) * at.d_ln_theta_dz - rate * dtheta_dz
            }
            Density::Exponential { rate } => {
                if theta < 0.0 { return (lp, 0.0); }
                let dlp_dtheta = -rate;
                dlp_dtheta * dtheta_dz
            }
            Density::LogUniform { lower, upper } => {
                if theta < *lower || theta > *upper || !at.ln_theta.is_finite() {
                    return (lp, 0.0);
                }
                // d/dz[−ln θ − const] = −d ln θ/dz. Under θ = eᶻ this is −1,
                // which the caller's jacobian_grad (+1) cancels → the z-scale
                // density is flat, as it must be.
                -at.d_ln_theta_dz
            }
            Density::TruncatedNormal { mean, sd, lower, upper } => {
                if theta < *lower || theta > *upper { return (lp, 0.0); }
                // The normalizer Z is constant in θ, so only the Gaussian kernel
                // contributes: d/dθ[−0.5((θ−μ)/σ)²] = −(θ−μ)/σ².
                let dlp_dtheta = -(theta - mean) / (sd * sd);
                dlp_dtheta * dtheta_dz
            }
        };
        (lp, dlp_dz)
    }

    /// Model-scale prior log-density and its derivative `∂ log p(θ) / ∂θ` at
    /// natural parameter value `theta`.
    pub fn log_density_and_grad_theta(&self, theta: f64) -> (f64, f64) {
        self.log_density_and_grad_z(&PriorPoint::natural_with_derivs(theta), 1.0)
    }

    /// Distribution-family name (for diagnostics / transform-compat errors).
    pub fn kind_str(&self) -> &'static str {
        match self {
            Prior::Fixed(d) => d.kind_str(),
            Prior::Hierarchical(d) => d.kind_str(),
        }
    }

    /// The interval the prior's family puts its mass on (ends that are
    /// hyperparameter expressions taken at the family's widest). An
    /// estimated parameter's effective domain must lie within it.
    pub fn support(&self) -> (f64, f64) {
        match self {
            Prior::Fixed(d) => family_support(d),
            Prior::Hierarchical(d) => family_support(d),
        }
    }

    /// True if this prior depends on other parameters (a hierarchical leaf).
    pub fn is_hierarchical(&self) -> bool {
        matches!(self, Prior::Hierarchical(_))
    }

    /// Convert from the IR's `PriorDist` (fixed, constant-parameter priors).
    ///
    /// The IR's `LogNormal` maps to `TransformedNormal` (Normal on ln θ).
    /// `Fixed` (a known value) is not a prior — treated as `Flat` if seen
    /// here.
    pub fn from_ir(pd: &ir::parameter::PriorDist) -> Self {
        use ir::parameter::PriorDist;
        Prior::Fixed(match pd {
            PriorDist::Uniform(u) => Density::Uniform { lower: u.lower, upper: u.upper },
            PriorDist::Normal(p) => Density::Normal { mean: p.mean, sd: p.sd },
            PriorDist::LogNormal(p) => Density::TransformedNormal { mean: p.mu, sd: p.sigma },
            PriorDist::HalfNormal(p) => Density::HalfNormal { sigma: p.sigma },
            PriorDist::Beta(p) => Density::Beta { alpha: p.alpha, beta: p.beta },
            PriorDist::Gamma(p) => Density::Gamma { shape: p.shape, rate: p.rate },
            PriorDist::Exponential(p) => Density::Exponential { rate: p.rate },
            PriorDist::LogUniform(p) => Density::LogUniform { lower: p.lower, upper: p.upper },
            PriorDist::TruncatedNormal(p) => Density::TruncatedNormal {
                mean: p.mean,
                sd: p.sd,
                lower: p.lower,
                upper: p.upper,
            },
            PriorDist::Fixed(_) => Density::Flat,
        })
    }

    /// Convert from the IR's `HierarchicalPrior` (expression-valued parameters
    /// over hyperparents). A missing required arg becomes a `NaN`-producing
    /// constant so the density guards collapse to `-∞` (defence-in-depth — the
    /// compiler validates arg presence; this is the backstop).
    pub fn from_hierarchical_ir(hp: &ir::parameter::HierarchicalPrior) -> Self {
        use ir::parameter::HierarchicalKind as K;
        let arg = |k: &str| -> ParamArg {
            match hp.args.get(k) {
                Some(e) => ParamArg::Expr(e.clone()),
                None => ParamArg::Const(f64::NAN),
            }
        };
        Prior::Hierarchical(match hp.kind {
            K::Uniform => Density::Uniform { lower: arg("lower"), upper: arg("upper") },
            K::Normal => Density::Normal { mean: arg("mu"), sd: arg("sigma") },
            K::LogNormal => Density::TransformedNormal { mean: arg("mu"), sd: arg("sigma") },
            K::HalfNormal => Density::HalfNormal { sigma: arg("sigma") },
            K::Beta => Density::Beta { alpha: arg("alpha"), beta: arg("beta") },
            K::Gamma => Density::Gamma { shape: arg("shape"), rate: arg("rate") },
            K::Exponential => Density::Exponential { rate: arg("rate") },
        })
    }

    /// Fraction of this prior's probability mass cut off by `[lo, hi]`,
    /// returned as `Some((below_lo, above_hi))` where `below_lo = P(θ < lo)`
    /// and `above_hi = P(θ > hi)`. Returns `None` for improper (`Flat`) or
    /// `Hierarchical` priors (whose hyperparameters vary with sampler state).
    pub fn truncated_mass(&self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        match self {
            Prior::Fixed(d) => d.truncated_mass(lo, hi),
            Prior::Hierarchical(_) => None,
        }
    }
}

impl Density<f64> {
    /// Cumulative distribution function `F(x) = P(θ ≤ x)` on the natural scale.
    /// Returns `None` for improper (`Flat`) or invalid-parameter densities.
    pub fn cdf(&self, x: f64) -> Option<f64> {
        if x.is_nan() {
            return None;
        }
        let val = match *self {
            Density::Flat => return None,
            Density::Uniform { lower, upper } => {
                if !lower.is_finite() || !upper.is_finite() || lower >= upper {
                    return None;
                }
                if x <= lower {
                    0.0
                } else if x >= upper {
                    1.0
                } else {
                    (x - lower) / (upper - lower)
                }
            }
            Density::Normal { mean, sd } => {
                if !mean.is_finite() || !sd.is_finite() || sd <= 0.0 {
                    return None;
                }
                normal_cdf((x - mean) / sd)
            }
            Density::TransformedNormal { mean, sd } => {
                if !mean.is_finite() || !sd.is_finite() || sd <= 0.0 {
                    return None;
                }
                if x <= 0.0 {
                    0.0
                } else if x.is_infinite() {
                    1.0
                } else {
                    normal_cdf((x.ln() - mean) / sd)
                }
            }
            Density::HalfNormal { sigma } => {
                if !sigma.is_finite() || sigma <= 0.0 {
                    return None;
                }
                if x <= 0.0 {
                    0.0
                } else if x.is_infinite() {
                    1.0
                } else {
                    (2.0 * normal_cdf(x / sigma) - 1.0).clamp(0.0, 1.0)
                }
            }
            Density::Beta { alpha, beta } => {
                if !alpha.is_finite() || !beta.is_finite() || alpha <= 0.0 || beta <= 0.0 {
                    return None;
                }
                if x <= 0.0 {
                    0.0
                } else if x >= 1.0 {
                    1.0
                } else {
                    numerics::betai(alpha, beta, x)
                }
            }
            Density::Gamma { shape, rate } => {
                if !shape.is_finite() || !rate.is_finite() || shape <= 0.0 || rate <= 0.0 {
                    return None;
                }
                if x <= 0.0 {
                    0.0
                } else if x.is_infinite() {
                    1.0
                } else {
                    numerics::gammp(shape, rate * x)
                }
            }
            Density::Exponential { rate } => {
                if !rate.is_finite() || rate <= 0.0 {
                    return None;
                }
                if x <= 0.0 {
                    0.0
                } else if x.is_infinite() {
                    1.0
                } else {
                    (-(-rate * x).exp_m1()).clamp(0.0, 1.0)
                }
            }
            Density::LogUniform { lower, upper } => {
                if !lower.is_finite() || !upper.is_finite() || lower <= 0.0 || lower >= upper {
                    return None;
                }
                if x <= lower {
                    0.0
                } else if x >= upper {
                    1.0
                } else {
                    ((x / lower).ln() / (upper / lower).ln()).clamp(0.0, 1.0)
                }
            }
            Density::TruncatedNormal { mean, sd, lower, upper } => {
                if !mean.is_finite()
                    || !sd.is_finite()
                    || sd <= 0.0
                    || !lower.is_finite()
                    || !upper.is_finite()
                    || lower >= upper
                {
                    return None;
                }
                if x <= lower {
                    0.0
                } else if x >= upper {
                    1.0
                } else {
                    let f_lo = normal_cdf((lower - mean) / sd);
                    let f_hi = normal_cdf((upper - mean) / sd);
                    let denom = f_hi - f_lo;
                    if denom <= 0.0 {
                        return None;
                    }
                    ((normal_cdf((x - mean) / sd) - f_lo) / denom).clamp(0.0, 1.0)
                }
            }
        };
        val.is_finite().then_some(val.clamp(0.0, 1.0))
    }

    /// Fraction of probability mass cut off below `lo` and above `hi`.
    pub fn truncated_mass(&self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        let below = if lo.is_finite() { self.cdf(lo)? } else { 0.0 };
        let above = if hi.is_finite() { 1.0 - self.cdf(hi)? } else { 0.0 };
        Some((below.clamp(0.0, 1.0), above.clamp(0.0, 1.0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    // Convenience constructors keep the fixed-prior tests readable.
    fn flat() -> Prior {
        Prior::Fixed(Density::Flat)
    }
    fn normal(mean: f64, sd: f64) -> Prior {
        Prior::Fixed(Density::Normal { mean, sd })
    }

    #[test]
    fn flat_is_zero() {
        assert_eq!(flat().log_density(&PriorPoint::natural(0.5)), 0.0);
        assert_eq!(flat().log_density(&PriorPoint::natural(100.0)), 0.0);
    }

    #[test]
    fn uniform_within_bounds() {
        let p = Prior::Fixed(Density::Uniform { lower: 0.0, upper: 1.0 });
        // Inside: log(1/1) = 0
        assert!(approx_eq(p.log_density(&PriorPoint::natural(0.5)), 0.0, 1e-10));
        // Outside
        assert_eq!(p.log_density(&PriorPoint::natural(-0.1)), f64::NEG_INFINITY);
        assert_eq!(p.log_density(&PriorPoint::natural(1.1)), f64::NEG_INFINITY);
    }

    #[test]
    fn transformed_normal_natural_scale_integrates_to_one() {
        // TransformedNormal returns the natural-scale
        // log-density of a log-normal. Numerically integrate on the
        // natural axis and check the density integrates to ~1.
        let p = Prior::Fixed(Density::TransformedNormal { mean: 0.0, sd: 1.0 });
        let dx = 0.001;
        let total: f64 = (1..50_000)
            .map(|i| {
                let theta = i as f64 * dx;
                p.log_density(&PriorPoint::natural(theta)).exp() * dx
            })
            .sum();
        assert!(
            (total - 1.0).abs() < 1e-3,
            "log-normal density should integrate to ~1, got {}",
            total
        );
    }

    #[test]
    fn transformed_normal_plus_jacobian_equals_z_scale_normal() {
        // For transformed-space MH the density is
        //   log p̃(z) = log p(θ(z)) + log|dθ/dz|
        // For a log-normal(μ, σ) with Log transform log|dθ/dz| = z, so
        //   log p̃(z) = log N(z; μ, σ). Verify the identity holds.
        let p = Prior::Fixed(Density::TransformedNormal { mean: 1.0, sd: 0.5 });
        for &z in &[-1.0_f64, 0.0, 0.5, 1.0, 2.0] {
            let theta = z.exp();
            let log_natural = p.log_density(&PriorPoint::natural(theta));
            let log_z_scale_expected = {
                let z_score = (z - 1.0) / 0.5;
                -HALF_LN_2PI - 0.5_f64.ln() - 0.5 * z_score * z_score
            };
            let caller_added_jacobian = z; // log_jacobian for Log transform
            let log_z_scale_actual = log_natural + caller_added_jacobian;
            assert!(
                (log_z_scale_actual - log_z_scale_expected).abs() < 1e-10,
                "at z={}: natural+jacobian={} != z-scale normal={}",
                z,
                log_z_scale_actual,
                log_z_scale_expected
            );
        }
    }

    #[test]
    fn normal_peak_at_mean() {
        let p = normal(1.0, 0.5);
        let at_mean = p.log_density(&PriorPoint::natural(1.0));
        let off = p.log_density(&PriorPoint::natural(1.5));
        assert!(at_mean > off);
    }

    #[test]
    fn normal_log_density_is_normalized() {
        // N(0, 1) at x=0: -0.5 ln(2π) ≈ -0.9189385
        // N(0, 1) at x=1: -0.5 ln(2π) - 0.5 ≈ -1.4189385
        let p = normal(0.0, 1.0);
        assert!(approx_eq(p.log_density(&PriorPoint::natural(0.0)), -HALF_LN_2PI, 1e-10));
        assert!(approx_eq(p.log_density(&PriorPoint::natural(1.0)), -HALF_LN_2PI - 0.5, 1e-10));
        // Unit integral check via trapezoidal quadrature on the density.
        let dx = 0.001;
        let total: f64 = (-5000..=5000)
            .map(|i| {
                let x = i as f64 * dx;
                p.log_density(&PriorPoint::natural(x)).exp() * dx
            })
            .sum();
        assert!((total - 1.0).abs() < 1e-4, "density should integrate to ~1, got {}", total);
    }

    #[test]
    fn half_normal_nonnegative() {
        let p = Prior::Fixed(Density::HalfNormal { sigma: 1.0 });
        assert_eq!(p.log_density(&PriorPoint::natural(-0.5)), f64::NEG_INFINITY);
        assert!(p.log_density(&PriorPoint::natural(0.5)).is_finite());
    }

    #[test]
    fn gamma_positive() {
        let p = Prior::Fixed(Density::Gamma { shape: 2.0, rate: 1.0 });
        assert_eq!(p.log_density(&PriorPoint::natural(-0.1)), f64::NEG_INFINITY);
        assert_eq!(p.log_density(&PriorPoint::natural(0.0)), f64::NEG_INFINITY);
        assert!(p.log_density(&PriorPoint::natural(1.0)).is_finite());
        // Gamma(2, 1) mode at (k-1)/r = 1. Density higher at 1 than far from it.
        assert!(p.log_density(&PriorPoint::natural(1.0)) > p.log_density(&PriorPoint::natural(5.0)));
    }

    #[test]
    fn exponential_decays() {
        let p = Prior::Fixed(Density::Exponential { rate: 1.0 });
        assert!(p.log_density(&PriorPoint::natural(0.0)) > p.log_density(&PriorPoint::natural(1.0)));
        assert!(p.log_density(&PriorPoint::natural(1.0)) > p.log_density(&PriorPoint::natural(10.0)));
    }

    #[test]
    fn beta_on_unit_interval() {
        let p = Prior::Fixed(Density::Beta { alpha: 2.0, beta: 2.0 });
        assert_eq!(p.log_density(&PriorPoint::natural(0.0)), f64::NEG_INFINITY);
        assert_eq!(p.log_density(&PriorPoint::natural(1.0)), f64::NEG_INFINITY);
        // Symmetric Beta(2,2) peak at 0.5
        assert!(p.log_density(&PriorPoint::natural(0.5)) > p.log_density(&PriorPoint::natural(0.3)));
    }

    #[test]
    fn log_uniform_support_and_density() {
        let p = Prior::Fixed(Density::LogUniform { lower: 1e-3, upper: 1e0 });
        // Outside support → -inf.
        assert_eq!(p.log_density(&PriorPoint::natural(5e-4)), f64::NEG_INFINITY);
        assert_eq!(p.log_density(&PriorPoint::natural(2.0)), f64::NEG_INFINITY);
        // Natural-scale density integrates to ~1 over [lower, upper].
        let (lo, hi) = (1e-3_f64, 1e0_f64);
        let n = 200_000;
        let dx = (hi - lo) / n as f64;
        let total: f64 = (0..n)
            .map(|i| {
                let theta = lo + (i as f64 + 0.5) * dx;
                p.log_density(&PriorPoint::natural(theta)).exp() * dx
            })
            .sum();
        assert!(
            (total - 1.0).abs() < 1e-3,
            "log_uniform density should integrate to ~1, got {}",
            total
        );
    }

    #[test]
    fn log_uniform_flat_on_log_scale() {
        // On the z = ln θ scale the (Jacobian-adjusted) density is constant.
        let p = Prior::Fixed(Density::LogUniform { lower: 1e-4, upper: 1e2 });
        let pts = [1e-3_f64, 1e-1, 1.0, 50.0];
        let zdens: Vec<f64> = pts.iter().map(|&t| p.log_density(&PriorPoint::natural(t)) + t.ln()).collect();
        for w in zdens.windows(2) {
            assert!((w[0] - w[1]).abs() < 1e-12, "log_uniform not flat in z: {:?}", zdens);
        }
    }

    #[test]
    fn truncated_normal_support_and_density() {
        let p = Prior::Fixed(Density::TruncatedNormal {
            mean: 0.7,
            sd: 0.2,
            lower: 0.3,
            upper: 1.0,
        });
        // Outside [lower, upper] → -inf.
        assert_eq!(p.log_density(&PriorPoint::natural(0.2)), f64::NEG_INFINITY);
        assert_eq!(p.log_density(&PriorPoint::natural(1.1)), f64::NEG_INFINITY);
        // Density integrates to ~1 over [lower, upper].
        let (lo, hi) = (0.3_f64, 1.0_f64);
        let n = 200_000;
        let dx = (hi - lo) / n as f64;
        let total: f64 = (0..n)
            .map(|i| {
                let x = lo + (i as f64 + 0.5) * dx;
                p.log_density(&PriorPoint::natural(x)).exp() * dx
            })
            .sum();
        assert!(
            (total - 1.0).abs() < 1e-3,
            "truncated_normal density should integrate to ~1, got {}",
            total
        );
    }

    #[test]
    fn truncated_normal_renormalizes_above_untruncated() {
        // Truncation increases the in-support density relative to a plain
        // Normal (mass outside [lo,hi] is redistributed inward).
        let tn = Prior::Fixed(Density::TruncatedNormal {
            mean: 0.7,
            sd: 0.2,
            lower: 0.3,
            upper: 1.0,
        });
        let n = normal(0.7, 0.2);
        assert!(tn.log_density(&PriorPoint::natural(0.7)) > n.log_density(&PriorPoint::natural(0.7)));
    }

    #[test]
    fn from_ir_roundtrip() {
        use ir::parameter::*;
        let ir_prior = PriorDist::LogNormal(LogNormalPrior { mu: -1.0, sigma: 0.5 });
        match Prior::from_ir(&ir_prior) {
            Prior::Fixed(Density::TransformedNormal { mean, sd }) => {
                assert_eq!(mean, -1.0);
                assert_eq!(sd, 0.5);
            }
            _ => panic!("expected Fixed(TransformedNormal)"),
        }

        let ir_beta = PriorDist::Beta(BetaPrior { alpha: 2.0, beta: 5.0 });
        match Prior::from_ir(&ir_beta) {
            Prior::Fixed(Density::Beta { alpha, beta }) => {
                assert_eq!(alpha, 2.0);
                assert_eq!(beta, 5.0);
            }
            _ => panic!("expected Fixed(Beta)"),
        }

        let ir_fixed = PriorDist::Fixed(0.5);
        assert!(matches!(Prior::from_ir(&ir_fixed), Prior::Fixed(Density::Flat)));

        let ir_lu = PriorDist::LogUniform(LogUniformPrior { lower: 1e-5, upper: 1e-2 });
        match Prior::from_ir(&ir_lu) {
            Prior::Fixed(Density::LogUniform { lower, upper }) => {
                assert_eq!(lower, 1e-5);
                assert_eq!(upper, 1e-2);
            }
            _ => panic!("expected Fixed(LogUniform)"),
        }

        let ir_tn = PriorDist::TruncatedNormal(TruncatedNormalPrior {
            mean: 0.7,
            sd: 0.2,
            lower: 0.3,
            upper: 1.0,
        });
        match Prior::from_ir(&ir_tn) {
            Prior::Fixed(Density::TruncatedNormal { mean, sd, lower, upper }) => {
                assert_eq!(mean, 0.7);
                assert_eq!(sd, 0.2);
                assert_eq!(lower, 0.3);
                assert_eq!(upper, 1.0);
            }
            _ => panic!("expected Fixed(TruncatedNormal)"),
        }
    }

    /// `docs/dev/proposals/2026-10-29-support-keyed-transforms.md` §12.1: each
    /// log-family density evaluated at a transform's `prior_point(z)` equals
    /// the density evaluated directly at θ wherever θ is representable well
    /// inside the domain, on every §12.1 domain in the family's support. The point's logarithms come from z, the direct ones
    /// from θ, so agreement checks the map's logarithms, not only ln θ.
    #[test]
    fn densities_at_a_prior_point_match_direct_evaluation() {
        use crate::inference::types::Transform;
        let inf = f64::INFINITY;
        let positive = [(0.0, inf), (0.0, 1.0), (0.0, 2.0), (1e-6, 2.5), (1.0, 100.0)];
        let unit = [(0.0, 1.0), (0.1, 0.9)];
        let families: Vec<(Prior, &[(f64, f64)])> = vec![
            (Prior::Fixed(Density::TransformedNormal { mean: -0.5, sd: 0.8 }), &positive),
            (Prior::Fixed(Density::Gamma { shape: 2.5, rate: 1.5 }), &positive),
            (Prior::Fixed(Density::Beta { alpha: 2.0, beta: 5.0 }), &unit),
            (Prior::Fixed(Density::LogUniform { lower: 1e-6, upper: 2.5 }), &[(1e-6, 2.5)]),
        ];
        for (prior, domains) in &families {
            for &(lo, hi) in domains.iter() {
                for positive_kind in [false, true] {
                    let Ok(t) = Transform::for_domain(lo, hi, positive_kind) else { continue };
                    for z in [-6.0, -2.0, -0.3, 0.0, 0.8, 3.0, 6.0] {
                        let at = t.prior_point(z);
                        let direct = prior.log_density(&PriorPoint::natural(at.theta));
                        let via = prior.log_density(&at);
                        assert!(via.is_finite(), "{} on {:?} z={z}: {via}", prior.kind_str(), t);
                        assert!((via - direct).abs() <= 1e-9 * direct.abs().max(1.0),
                            "{} on {:?} at z={z} (θ={}): point {via} vs direct {direct}",
                            prior.kind_str(), t, at.theta);
                    }
                }
            }
        }
        // Where θ itself rounds to the end, the point's density stays finite
        // and equals its closed form in z: log_normal on [0, ∞) at z = −800.
        let t = Transform::LowerBounded { lo: 0.0 };
        let p = Prior::Fixed(Density::TransformedNormal { mean: -0.5, sd: 0.8 });
        let z = -800.0_f64;
        let u = (z + 0.5) / 0.8;
        assert_eq!(p.log_density(&t.prior_point(z)), -z - HALF_LN_2PI - 0.8_f64.ln() - 0.5 * u * u);
        assert_eq!(p.log_density(&PriorPoint::natural(t.inverse(z))), f64::NEG_INFINITY,
            "θ = 0 directly has no finite log");
    }

    #[test]
    fn truncated_mass_matches_analytical_tails() {
        // Exponential(rate = 20.8): lower bound 0.044 cuts ~60% below.
        let exp_p = Prior::Fixed(Density::Exponential { rate: 20.8 });
        let (below, above) = exp_p.truncated_mass(0.044, f64::INFINITY).unwrap();
        let expected_below = 1.0 - (-20.8 * 0.044_f64).exp();
        assert!((below - expected_below).abs() < 1e-12);
        assert_eq!(above, 0.0);

        // Beta(12, 8) (mean 0.6): upper bound 0.66 cuts ~30% above, 0 below 0.
        let beta_p = Prior::Fixed(Density::Beta { alpha: 12.0, beta: 8.0 });
        let (b_lo, b_hi) = beta_p.truncated_mass(0.0, 0.66).unwrap();
        assert_eq!(b_lo, 0.0);
        assert!(b_hi > 0.25 && b_hi < 0.35, "b_hi={b_hi}");

        // Normal(0, 1) on [-1.96, 1.96]: ~2.5% each side.
        let norm_p = Prior::Fixed(Density::Normal { mean: 0.0, sd: 1.0 });
        let (n_lo, n_hi) = norm_p.truncated_mass(-1.9599639845, 1.9599639845).unwrap();
        assert!((n_lo - 0.025).abs() < 1e-6);
        assert!((n_hi - 0.025).abs() < 1e-6);

        // LogNormal(0, 1) on [1, inf): median 1 cuts exactly 50% below.
        let ln_p = Prior::Fixed(Density::TransformedNormal { mean: 0.0, sd: 1.0 });
        let (l_lo, l_hi) = ln_p.truncated_mass(1.0, f64::INFINITY).unwrap();
        assert!((l_lo - 0.5).abs() < 1e-12);
        assert_eq!(l_hi, 0.0);

        // Gamma(1, 2) == Exponential(2).
        let gam_p = Prior::Fixed(Density::Gamma { shape: 1.0, rate: 2.0 });
        let (g_lo, g_hi) = gam_p.truncated_mass(0.5, 2.0).unwrap();
        assert!((g_lo - (1.0 - (-1.0_f64).exp())).abs() < 1e-12);
        assert!((g_hi - (-4.0_f64).exp()).abs() < 1e-12);

        // Flat returns None.
        assert!(Prior::Fixed(Density::Flat).truncated_mass(0.0, 1.0).is_none());
    }
}
