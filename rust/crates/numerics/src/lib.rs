//! Special functions shared across the camdl workspace.
//!
//! Pure, dependency-free numeric primitives (only `libm` for `erfc`), with no
//! camdl-domain types, so the inference engine (`sim`, which re-exports
//! several of them from `inference::obs_loglik`) and the standalone
//! `external-harness` validation tool share one copy.

use std::f64::consts::{PI, SQRT_2};

/// Log-gamma function `ln|Γ(x)|` by the Lanczos approximation, with the
/// reflection formula below 0.5. Accurate to ~15 significant digits for
/// x > 0.5.
pub fn lgamma(x: f64) -> f64 {
    // Lanczos approximation, g = 7, n = 9.
    const G: f64 = 7.0;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.5203681218851,
        -1259.1392167224028,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507343278686905,
        -0.13857109526572012,
        9.984_369_578_019_572e-6,
        1.5056327351493116e-7,
    ];

    if x < 0.5 {
        // Reflection: Γ(x)Γ(1-x) = π / sin(πx). We return ln|Γ| (Γ is negative on
        // (-1,0),(-3,-2),… where sin(πx)<0), so take ln|sin(πx)| — a bare
        // `ln(π/sin(πx))` is `ln(negative) = NaN` there. Callers only pass x>0;
        // this keeps the `pub` fn correct for negative args too.
        return PI.ln() - (PI * x).sin().abs().ln() - lgamma(1.0 - x);
    }

    let x = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (x + i as f64);
    }
    let t = x + G + 0.5;
    0.5 * (2.0 * PI).ln() + (t.ln() * (x + 0.5)) - t + sum.ln()
}

/// Digamma function ψ(x) = d/dx ln Γ(x).
///
/// Asymptotic expansion for x > 6, recurrence ψ(x+1) = ψ(x) + 1/x
/// for smaller x. Accurate to ~14 digits.
pub fn digamma(mut x: f64) -> f64 {
    if x <= 0.0 && x == x.floor() {
        return f64::NAN;
    }
    if x < 0.0 {
        return digamma(1.0 - x) - PI / (PI * x).tan();
    }
    let mut result = 0.0;
    while x < 6.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let x2 = 1.0 / (x * x);
    result + x.ln() - 0.5 / x
        - x2 * (1.0/12.0 - x2 * (1.0/120.0 - x2 * (1.0/252.0
        - x2 * (1.0/240.0 - x2 * 1.0/132.0))))
}

/// Log-density of Gamma(x; shape, scale).
///
/// log p(x | a, b) = (a-1)·ln(x) - x/b - a·ln(b) - lgamma(a)
pub fn log_gamma_density(x: f64, shape: f64, scale: f64) -> f64 {
    if x <= 0.0 || shape <= 0.0 || scale <= 0.0 {
        return f64::NEG_INFINITY;
    }
    (shape - 1.0) * x.ln() - x / scale - shape * scale.ln() - lgamma(shape)
}

/// Standard normal CDF Φ(x) = 0.5·erfc(-x/√2).
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x / SQRT_2)
}

/// Inverse standard normal CDF (probit), Φ⁻¹(p) for p ∈ (0, 1).
///
/// Acklam's rational approximation (P. J. Acklam, "An algorithm for computing
/// the inverse normal cumulative distribution function", a web note archived
/// at `web.archive.org/web/20070930045715/http://home.online.no/~pjacklam/notes/invnorm/`):
/// a central rational function for `p ∈ [0.02425, 0.97575]` and a tail
/// rational function in `√(−2 ln p)` outside it, with relative error below
/// 1.15e-9 over the whole range. The note's optional refinement step is not
/// applied. Used for exact inverse-CDF sampling
/// of truncated distributions (`log_uniform`, `truncated_normal` prior
/// draws) so the draw lands inside the support without rejection. `libm`
/// 0.2 has no `erfinv`, hence the explicit polynomial here.
pub fn normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
         1.38357751867269e+02, -3.066479806614716e+01,  2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
         7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
         3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;
    // Clamp away from the open-interval endpoints so callers passing 0 or 1
    // (e.g. a rounded uniform draw) get a finite, monotone result.
    let p = p.clamp(1e-300, 1.0 - 1e-16);
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0]*q + C[1])*q + C[2])*q + C[3])*q + C[4])*q + C[5])
            / ((((D[0]*q + D[1])*q + D[2])*q + D[3])*q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0]*r + A[1])*r + A[2])*r + A[3])*r + A[4])*r + A[5]) * q
            / (((((B[0]*r + B[1])*r + B[2])*r + B[3])*r + B[4])*r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0]*q + C[1])*q + C[2])*q + C[3])*q + C[4])*q + C[5])
            / ((((D[0]*q + D[1])*q + D[2])*q + D[3])*q + 1.0)
    }
}

/// Regularized lower incomplete gamma `P(a, x) = γ(a,x)/Γ(a)`, for `a > 0`,
/// `x ≥ 0`. Power series for `x < a+1`, Lentz continued fraction (for the upper
/// tail `Q = 1−P`) otherwise — the standard split (DiDonato & Morris 1986,
/// ACM TOMS Alg. 654; Cephes; Numerical Recipes §6.2). Returns a value in
/// `[0, 1]`; `NaN` for `a ≤ 0` or `x < 0`.
pub fn gammp(a: f64, x: f64) -> f64 {
    if a <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    let lg_a = lgamma(a);
    if x < a + 1.0 {
        // Series: P(a,x) = e^{a ln x − x − lnΓ(a)} · Σ_{n≥0} x^n / (a(a+1)…(a+n)).
        let mut ap = a;
        let mut del = 1.0 / a;
        let mut sum = del;
        for _ in 0..1000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-16 {
                break;
            }
        }
        (sum.ln() + a * x.ln() - x - lg_a).exp().min(1.0)
    } else {
        // Lentz continued fraction for Q(a,x); P = 1 − Q.
        const TINY: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..1000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-16 {
                break;
            }
        }
        1.0 - (a * x.ln() - x - lg_a + h.ln()).exp()
    }
}

/// Density of `Gamma(a, 1)` at `x`: `x^{a−1} e^{−x} / Γ(a)` — this is `dP/dx` for
/// [`gammp`], the Newton derivative used by [`gammp_inv`].
fn gamma_pdf_unit(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    ((a - 1.0) * x.ln() - x - lgamma(a)).exp()
}

/// Inverse regularized lower incomplete gamma: the `p`-quantile of `Gamma(a, 1)`
/// — returns `x` with `P(a, x) = p`, for `a > 0`, `p ∈ (0, 1)`.
///
/// A closed-form initial guess (Wilson–Hilferty for `a > 1`, the small-`x` series
/// inversion `x ≈ (p·Γ(a+1))^{1/a}` for `a ≤ 1`) refined by Newton's method on
/// [`gammp`], bracketed by bisection for global safety. Converges to full-`f64`
/// precision for all shapes — including `a < 1`, where the bare Wilson–Hilferty
/// guess is biased and, used as the quantile itself, clamps a growing fraction
/// of draws to zero. This is the exact Gamma quantile that inverse-CDF
/// sampling needs.
pub fn gammp_inv(a: f64, p: f64) -> f64 {
    if a <= 0.0 {
        return f64::NAN;
    }
    let p = p.clamp(f64::MIN_POSITIVE, 1.0 - 1e-16);
    // Closed-form initial guess.
    let mut x = if a > 1.0 {
        let t = normal_quantile(p);
        let c = 1.0 / (9.0 * a);
        let g = 1.0 - c + t * c.sqrt();
        a * g * g * g
    } else {
        // P(a,x) ≈ x^a / Γ(a+1) as x→0  ⇒  x ≈ (p·Γ(a+1))^(1/a).
        ((p.ln() + lgamma(a + 1.0)) / a).exp()
    };
    if !x.is_finite() || x <= 0.0 {
        x = 1e-8;
    }
    // Safeguarded Newton: maintain a [lo, hi] bracket; bisect when a Newton step
    // would leave it or the density underflows.
    let mut lo = 0.0f64;
    let mut hi = f64::INFINITY;
    for _ in 0..100 {
        let err = gammp(a, x) - p;
        if err > 0.0 {
            hi = x;
        } else {
            lo = x;
        }
        let pdf = gamma_pdf_unit(a, x);
        let mut xnew = if pdf > 0.0 { x - err / pdf } else { f64::NAN };
        if !(xnew.is_finite() && xnew > lo && xnew < hi) {
            xnew = if hi.is_finite() { 0.5 * (lo + hi) } else { (2.0 * x).max(1e-8) };
        }
        if (xnew - x).abs() <= x.abs() * 1e-13 + 1e-300 {
            return xnew;
        }
        x = xnew;
    }
    x
}

/// Regularized incomplete beta function `I_x(a, b) = B(x; a, b) / B(a, b)`,
/// the CDF of `Beta(a, b)` at `x ∈ [0, 1]`, for `a > 0`, `b > 0`.
///
/// Uses the symmetry relation `I_x(a, b) = 1 − I_{1−x}(b, a)` when
/// `x > (a + 1) / (a + b + 2)` and evaluates Lentz's continued fraction
/// (Numerical Recipes §6.4; DiDonato & Morris 1992). Returns a value in
/// `[0, 1]`; `NaN` for `a ≤ 0`, `b ≤ 0`, or non-finite inputs.
pub fn betai(a: f64, b: f64, x: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !x.is_finite() || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (lgamma(a + b) - lgamma(a) - lgamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

/// Continued fraction for the regularized incomplete beta function via
/// modified Lentz's method.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        // Even step.
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        // Odd step.
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Numerically stable log-sum-exp.
///
/// The two infinite maxima are distinguished: if `max = +∞`, at least one
/// entry is +∞ and the result is +∞; if `max = −∞`, every entry is −∞ (or the
/// slice is empty) and the result is −∞.
pub fn log_sum_exp(log_values: &[f64]) -> f64 {
    let max = log_values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY { return f64::NEG_INFINITY; }
    if max == f64::INFINITY { return f64::INFINITY; }
    max + log_values.iter().map(|&lv| (lv - max).exp()).sum::<f64>().ln()
}

/// Sample standard deviation (N-1 denominator). Returns 0.0 for len<2.
pub fn sample_sd(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    var.sqrt()
}

/// Numerically stable log-mean-exp: `log(M⁻¹ Σ exp(x_i))`.
///
/// Returns:
/// - `NEG_INFINITY` for empty input or when every entry is `NEG_INFINITY`.
/// - `NaN` if any entry is `NaN`.
/// - `INFINITY` if any entry is `+∞` (and none is `NaN`).
pub fn logmeanexp(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NEG_INFINITY;
    }
    if xs.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let m = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    let mean_shifted = xs.iter().map(|&x| (x - m).exp()).sum::<f64>() / xs.len() as f64;
    m + mean_shifted.ln()
}

/// Effective sample size of replicate likelihood weights `w_i = exp(x_i - m)`,
/// matching `pomp::logmeanexp(x, ess = TRUE)` (Kish's `(Σ w_i)² / Σ w_i²`).
///
/// Lies in `[1, M]` whenever at least one entry is finite: `M` when every
/// replicate agrees and `1` when one replicate carries all the likelihood
/// weight (including when `M - 1` replicates are `-∞`). Returns `NaN` when the
/// input is empty, contains `NaN`, or has no finite maximum (all `-∞` or any
/// `+∞`).
pub fn replicate_ess(xs: &[f64]) -> f64 {
    if xs.is_empty() || xs.iter().any(|x| x.is_nan()) {
        return f64::NAN;
    }
    let m = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return f64::NAN;
    }
    let mut sum_w = 0.0;
    let mut sum_w2 = 0.0;
    for &x in xs {
        let w = (x - m).exp();
        sum_w += w;
        sum_w2 += w * w;
    }
    (sum_w * sum_w) / sum_w2
}

/// `logmeanexp` plus a leave-one-out jackknife standard error of the combined
/// estimate, matching `pomp::logmeanexp(x, se = TRUE)`. Returns
/// `(log(mean(exp(xs))), SE)`.
///
/// With `jk_k = logmeanexp(xs without k)` for `k = 0..M`,
/// `SE = ((M - 1) / √M) · SD(jk_0, ..., jk_{M-1})`.
///
/// Why jackknife rather than the delta-method formula `SD(L_i) / (L̄ · √M)`:
/// for any `M` non-negative likelihoods `L_i >= 0`, the sample coefficient of
/// variation satisfies `SD(L) / L̄ <= √M`, which algebraically caps the
/// delta-method SE at `1.0` regardless of `M` or how far apart the replicates
/// lie. When one replicate carries nearly all likelihood weight (spread
/// `>= 1` nat), the delta method compresses against `1.0` and hides extreme
/// fragility, while the jackknife measures the actual leave-one-out drop. When
/// per-replicate noise is small (`σ << 1`), both agree closely (`≈ σ / √M`).
///
/// Each leave-one-out value is computed directly with max-shift rather than by
/// subtracting `exp(x_k - m)` from the full sum, avoiding catastrophic
/// cancellation when `x_k` is the dominant replicate.
///
/// Returns:
/// - `(NEG_INFINITY, NaN)` for empty input.
/// - `(value, NaN)` for a single-element input (no variance estimate from one
///   replicate).
/// - `(NaN, NaN)` if the input contains `NaN`.
/// - `(max, NaN)` when all entries are `-∞` or any entry is `+∞`.
/// - `(value, NaN)` when `M >= 2` and fewer than two entries are finite
///   (dropping the lone finite entry gives `-∞`, so the jackknife SE is
///   undefined).
pub fn logmeanexp_with_se(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (f64::NEG_INFINITY, f64::NAN);
    }
    if xs.iter().any(|x| x.is_nan()) {
        return (f64::NAN, f64::NAN);
    }
    if xs.len() == 1 {
        return (xs[0], f64::NAN);
    }
    let val = logmeanexp(xs);
    if !val.is_finite() {
        return (val, f64::NAN);
    }
    let n = xs.len();
    let mut jk = Vec::with_capacity(n);
    let mut sub = Vec::with_capacity(n - 1);
    for skip in 0..n {
        sub.clear();
        for (i, &x) in xs.iter().enumerate() {
            if i != skip {
                sub.push(x);
            }
        }
        let loo = logmeanexp(&sub);
        if !loo.is_finite() {
            // Only one finite replicate: leaving it out yields -inf, so
            // uncertainty cannot be estimated.
            return (val, f64::NAN);
        }
        jk.push(loo);
    }
    let nf = n as f64;
    let se = ((n - 1) as f64) * sample_sd(&jk) / nf.sqrt();
    (val, se)
}

/// The outcome of a single particle-filter replicate.
///
/// Distinguishes a valid zero-likelihood realization (`Collapsed`, `L̂_i = 0`,
/// genuine zero observation support) from a computational failure (`Failed`,
/// heuristic early termination such as `PFDegenerate`, out-of-domain / NaN
/// arguments, underflow, or runtime error).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReplicateOutcome {
    /// Completed with a finite log-likelihood estimate.
    Ok(f64),
    /// Completed with genuine zero likelihood (`L̂_i = 0`, `log L̂_i = -∞`).
    /// This is a valid realization of the unbiased likelihood estimator and
    /// enters log-mean-exp with weight zero.
    Collapsed,
    /// Computational failure (heuristic abort, domain/NaN error, underflow, or
    /// runtime error). Not a valid zero-likelihood realization.
    Failed,
}

impl ReplicateOutcome {
    /// Tabular status label written to `replicates.tsv` and `--replicates-out`.
    pub fn status_str(self) -> &'static str {
        match self {
            ReplicateOutcome::Ok(_) => "ok",
            ReplicateOutcome::Collapsed => "collapsed",
            ReplicateOutcome::Failed => "failed",
        }
    }
}

/// Summary of `M` replicate particle-filter outcomes combined on the
/// likelihood scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CombinedReplicates {
    /// Combined log-likelihood (`logmeanexp`), `Some(-∞)` when every replicate
    /// genuinely collapsed (`n_failed == 0 && n_ok == 0`), and `None` when any
    /// replicate failed computationally or the input is empty.
    pub loglik: Option<f64>,
    /// Leave-one-out jackknife standard error of `loglik`; present iff
    /// `n_failed == 0`, `M >= 2`, and at least two replicates are finite.
    pub loglik_se: Option<f64>,
    /// Sample standard deviation of the individual replicates' log-likelihoods;
    /// present iff `n_failed == 0`, `n_collapsed == 0`, and `M >= 2`.
    pub replicate_loglik_sd: Option<f64>,
    /// Effective sample size of the replicate likelihood weights (`[1, M]`);
    /// present iff `n_failed == 0`, `n_ok >= 1`, and `M >= 2`.
    pub replicate_ess: Option<f64>,
    pub n_ok: usize,
    pub n_collapsed: usize,
    pub n_failed: usize,
}

/// Combine replicate particle-filter outcomes on the likelihood scale.
///
/// - Any `ReplicateOutcome::Failed` (or non-finite `Ok`) invalidates the
///   combined estimate (`loglik = None`), because the failed replicate's
///   likelihood is unknown rather than zero.
/// - `ReplicateOutcome::Collapsed` enters log-mean-exp as `-∞` (`L̂_i = 0`),
///   so combining `M` replicates with at least one `Ok` still yields a finite
///   unbiased-likelihood-scale estimate. When every replicate collapsed,
///   `loglik = Some(-∞)`.
pub fn combine_replicates(outcomes: &[ReplicateOutcome]) -> CombinedReplicates {
    let mut n_ok = 0usize;
    let mut n_collapsed = 0usize;
    let mut n_failed = 0usize;
    let mut xs = Vec::with_capacity(outcomes.len());
    for &o in outcomes {
        match o {
            ReplicateOutcome::Ok(ll) if ll.is_finite() => {
                n_ok += 1;
                xs.push(ll);
            }
            ReplicateOutcome::Collapsed => {
                n_collapsed += 1;
                xs.push(f64::NEG_INFINITY);
            }
            ReplicateOutcome::Ok(_) | ReplicateOutcome::Failed => {
                n_failed += 1;
            }
        }
    }
    if outcomes.is_empty() || n_failed > 0 {
        return CombinedReplicates {
            loglik: None,
            loglik_se: None,
            replicate_loglik_sd: None,
            replicate_ess: None,
            n_ok,
            n_collapsed,
            n_failed,
        };
    }
    if n_ok == 0 {
        return CombinedReplicates {
            loglik: Some(f64::NEG_INFINITY),
            loglik_se: None,
            replicate_loglik_sd: None,
            replicate_ess: None,
            n_ok,
            n_collapsed,
            n_failed,
        };
    }
    let m = xs.len();
    let (ll, se) = logmeanexp_with_se(&xs);
    let loglik_se = (m >= 2 && se.is_finite()).then_some(se);
    let replicate_loglik_sd = (m >= 2 && n_collapsed == 0).then(|| sample_sd(&xs));
    let replicate_ess = (m >= 2).then(|| replicate_ess(&xs)).filter(|e| e.is_finite());
    CombinedReplicates {
        loglik: Some(ll),
        loglik_se,
        replicate_loglik_sd,
        replicate_ess,
        n_ok,
        n_collapsed,
        n_failed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) -> bool { (a - b).abs() < tol }

    fn rel_close(got: f64, want: f64, rel: f64) -> bool {
        (got - want).abs() <= rel * want.abs().max(1e-30)
    }

    #[test]
    fn gammp_matches_scipy() {
        // scipy.special.gammainc oracles.
        let cases = [
            (0.1, 0.05, 0.775538635451031),
            (0.1, 0.5, 0.941402445890133),
            (0.355, 0.355, 0.711868215208794),
            (0.355, 2.0, 0.972243225728695),
            (0.5, 0.5, 0.682689492137086),
            (1.0, 1.0, 0.632120558828558),
            (2.0, 2.0, 0.593994150290162),
            (5.0, 2.0, 0.052653017343711),
            (5.0, 5.0, 0.559506714934788),
        ];
        for (a, x, want) in cases {
            let got = gammp(a, x);
            assert!(approx(got, want, 1e-12), "gammp({a},{x})={got}, want {want}");
        }
        assert_eq!(gammp(1.0, 0.0), 0.0);
    }

    #[test]
    fn gammp_inv_matches_scipy() {
        // scipy.special.gammaincinv oracles — the Gamma(a,1) quantile. Covers
        // a < 1, where Wilson-Hilferty alone is wrong and clamps to 0.
        let cases = [
            (0.355, 0.01, 0.000001677009944),
            (0.355, 0.1, 0.001101005107799),
            (0.355, 0.5, 0.111002149998881),
            (0.355, 0.9, 1.022888552316707),
            (0.355, 0.99, 2.844489838346098),
            (0.1, 0.5, 0.000593391104460),
            (0.1, 0.99, 1.588477817929504),
            (0.5, 0.5, 0.227468211559786),
            (1.0, 0.5, 0.693147180559946),
            (2.0, 0.5, 1.678346990016661),
            (5.0, 0.99, 11.604625579477178),
        ];
        for (a, p, want) in cases {
            let got = gammp_inv(a, p);
            assert!(rel_close(got, want, 1e-6), "gammp_inv({a},{p})={got}, want {want}");
        }
    }

    #[test]
    fn gammp_inv_round_trips_and_has_no_atom_at_zero() {
        // gammp(a, gammp_inv(a, p)) == p across shapes incl. a<1, and the quantile
        // is strictly positive — no atom at 0, which the WH clamp would put there.
        for &a in &[0.1, 0.355, 0.5, 1.0, 2.0, 5.0] {
            for &p in &[0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99] {
                let x = gammp_inv(a, p);
                assert!(x > 0.0, "quantile must be > 0 (no atom): a={a}, p={p} -> {x}");
                assert!(approx(gammp(a, x), p, 1e-9), "round-trip a={a} p={p}");
            }
        }
    }

    #[test]
    fn lgamma_negative_args() {
        // Reflection must handle x<0 (returns ln|Γ|); a bare ln(π/sin(πx)) is
        // NaN where sin(πx)<0, i.e. x in (-1,0),(-3,-2),… (gh#373).
        // scipy.special.gammaln oracles (covers both sin>0 and sin<0 regions).
        let cases = [
            (-0.5, 1.265512123484645),
            (-0.1, 2.368961332728789),
            (-1.5, 0.860047015376481),
            (-2.5, -0.056243716497674),
            (-2.7, -0.071407085315646),
            (-3.5, -1.309006684993042),
        ];
        for (x, want) in cases {
            let got = lgamma(x);
            assert!(got.is_finite(), "lgamma({x}) must be finite, got {got}");
            assert!(approx(got, want, 1e-10), "lgamma({x})={got}, want {want}");
        }
    }

    #[test]
    fn lgamma_known_values() {
        assert!(approx(lgamma(1.0), 0.0, 1e-12));          // Γ(1) = 1
        assert!(approx(lgamma(2.0), 0.0, 1e-12));          // Γ(2) = 1
        assert!(approx(lgamma(5.0), (24.0_f64).ln(), 1e-10)); // Γ(5) = 24
        assert!(approx(lgamma(0.5), PI.sqrt().ln(), 1e-10));  // Γ(½) = √π
    }

    #[test]
    fn digamma_known_values() {
        // ψ(1) = -γ (Euler–Mascheroni); ψ(2) = 1 - γ.
        let gamma = 0.577_215_664_901_532_9;
        assert!(approx(digamma(1.0), -gamma, 1e-10));
        assert!(approx(digamma(2.0), 1.0 - gamma, 1e-10));
        // Recurrence ψ(x+1) = ψ(x) + 1/x.
        assert!(approx(digamma(6.5), digamma(5.5) + 1.0 / 5.5, 1e-12));
    }

    #[test]
    fn normal_cdf_anchors() {
        assert!(approx(normal_cdf(0.0), 0.5, 1e-12));
        assert!(approx(normal_cdf(1.959_963_984_540_054), 0.975, 1e-9));
    }

    #[test]
    fn normal_quantile_inverts_cdf() {
        assert!(approx(normal_quantile(0.975), 1.959_963_984_540_054, 1e-6));
        for &p in &[0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99] {
            assert!(approx(normal_cdf(normal_quantile(p)), p, 1e-7), "round-trip p={p}");
        }
        // Endpoint inputs are clamped to a finite, monotone result.
        assert!(normal_quantile(0.0).is_finite());
        assert!(normal_quantile(1.0).is_finite());
        assert!(normal_quantile(0.0) < normal_quantile(1.0));
    }

    #[test]
    fn log_gamma_density_matches_manual() {
        // Gamma(x=2; shape=2, scale=1): (2-1)·ln2 - 2 - 2·ln1 - lgamma(2)
        let expect = (2.0_f64).ln() - 2.0 - 0.0 - lgamma(2.0);
        assert!(approx(log_gamma_density(2.0, 2.0, 1.0), expect, 1e-12));
        assert_eq!(log_gamma_density(-1.0, 2.0, 1.0), f64::NEG_INFINITY);
    }

    #[test]
    fn sample_sd_basic() {
        assert_eq!(sample_sd(&[]), 0.0);
        assert_eq!(sample_sd(&[5.0]), 0.0);
        // sd of [1, 2, 3, 4, 5] is sqrt(2.5) ≈ 1.5811 with N-1 denom.
        let got = sample_sd(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!((got - 2.5f64.sqrt()).abs() < 1e-9, "got {}", got);
    }

    #[test]
    fn logmeanexp_with_se_constant_input_zero_se() {
        // Identical replicates → SE = 0 (no per-rep spread).
        let (val, se) = logmeanexp_with_se(&[-7.3, -7.3, -7.3, -7.3]);
        assert!((val - (-7.3)).abs() < 1e-12);
        assert!(se.abs() < 1e-12, "constant input should give SE = 0, got {}", se);
    }

    #[test]
    fn logmeanexp_with_se_is_numerically_stable() {
        // Naive exp of -1e6 underflows to 0; stable form must not.
        // log((e^-1e6 + e^0)/2) = log(1/2) ≈ -0.6931 (the -1e6 term
        // is negligible). Naive implementation would return -inf.
        let (val, _) = logmeanexp_with_se(&[-1e6, 0.0]);
        assert!((val - (-(2.0f64).ln())).abs() < 1e-9, "got {}", val);
    }

    #[test]
    fn logmeanexp_with_se_matches_pf_bias_example() {
        // Two PF reps ℓ = [-100, -98]. logmeanexp > arithmetic mean
        // (Jensen): log((e^-100 + e^-98)/2) = -98 + log((e^-2+1)/2).
        let xs = [-100.0, -98.0];
        let (val, _) = logmeanexp_with_se(&xs);
        let arith = (xs[0] + xs[1]) / 2.0;
        assert!(val > arith,
            "logmeanexp {} should exceed arithmetic mean {}", val, arith);
        let expected = -98.0 + ((1.0 + (-2f64).exp()) / 2.0).ln();
        assert!((val - expected).abs() < 1e-9, "got {}, expected {}", val, expected);
    }

    #[test]
    fn logmeanexp_with_se_known_two_replicate_case() {
        // Two replicates ℓ = [-100, -98].
        // Leave-one-out values are [-98, -100], sd = √2,
        // jackknife SE = (2 - 1) * √2 / √2 = 1.0 = |x1 - x2| / 2.
        let xs = [-100.0, -98.0];
        let (val, se) = logmeanexp_with_se(&xs);
        let expected_val = -98.0 + ((1.0 + (-2f64).exp()) / 2.0).ln();
        assert!((val - expected_val).abs() < 1e-12);
        assert!((se - 1.0).abs() < 1e-12, "got {se}, expected 1.0");
    }

    #[test]
    fn logmeanexp_with_se_matches_pomp_four_replicate_oracle() {
        // London measles 4-replicate example compared against pomp::logmeanexp(x, se=TRUE, ess=TRUE).
        let xs = [-2981.9086, -2985.4230, -2987.6735, -2979.9767];
        let (val, se) = logmeanexp_with_se(&xs);
        assert!((val - (-2981.223546)).abs() < 1e-5, "val={val}");
        assert!((se - 1.497461).abs() < 1e-5, "se={se}");
        let ess = replicate_ess(&xs);
        assert!((ess - 1.294477).abs() < 1e-5, "ess={ess}");
    }

    #[test]
    fn logmeanexp_with_se_has_no_unit_ceiling_when_one_replicate_dominates() {
        // Delta-method SE is algebraically bounded by 1.0 regardless of spread.
        // Jackknife must reflect the actual drop when the dominant replicate is removed.
        let xs = [0.0, -100.0, -100.0, -100.0];
        let (_, se) = logmeanexp_with_se(&xs);
        assert!(se > 70.0 && (se - 74.1760).abs() < 1e-3, "got {se}");
    }

    #[test]
    fn logmeanexp_with_se_matches_naive_in_small_variance_limit() {
        // When per-rep variance is small (σ ≪ 1 nat), jackknife SE of
        // logmeanexp converges to sd(x)/√M to first order.
        let xs = [-100.0, -100.05, -99.95, -100.0, -100.0];
        let (_, se) = logmeanexp_with_se(&xs);
        let naive = sample_sd(&xs) / (xs.len() as f64).sqrt();
        let rel_diff = (se - naive).abs() / naive;
        assert!(rel_diff < 0.05,
            "jackknife SE ({}) and naïve SE ({}) should agree within 5% \
             in small-variance regime (rel diff {})",
            se, naive, rel_diff);
    }

    #[test]
    fn logmeanexp_with_se_diverges_from_naive_when_variance_large() {
        // Outside the small-variance regime, jackknife SE differs from sd(x)/√M.
        let xs = [-105.0, -100.0, -95.0];
        let (_, se) = logmeanexp_with_se(&xs);
        let naive = sample_sd(&xs) / (xs.len() as f64).sqrt();
        let rel_diff = (se - naive).abs() / naive;
        assert!(rel_diff > 0.05,
            "jackknife SE ({}) and naïve SE ({}) should disagree noticeably \
             outside the small-variance regime (rel diff {})",
            se, naive, rel_diff);
    }

    #[test]
    fn logmeanexp_with_se_edge_cases() {
        // Empty input: value is -inf, SE is NaN.
        let (v, s) = logmeanexp_with_se(&[]);
        assert!(v.is_infinite() && v.is_sign_negative());
        assert!(s.is_nan());
        // Single-element input: value is preserved, SE is NaN (cannot estimate variance from 1 rep).
        let (v, s) = logmeanexp_with_se(&[5.0]);
        assert!((v - 5.0).abs() < 1e-12);
        assert!(s.is_nan());
        // NaN propagates to both fields.
        let (v, s) = logmeanexp_with_se(&[f64::NAN, 0.0]);
        assert!(v.is_nan() && s.is_nan());
        // All -inf: value is -inf, SE is NaN (undefined).
        let (v, s) = logmeanexp_with_se(&[f64::NEG_INFINITY, f64::NEG_INFINITY]);
        assert!(v.is_infinite() && v.is_sign_negative());
        assert!(s.is_nan());
        // Three finite + one -inf: logmeanexp and jackknife SE are both finite.
        let (v, s) = logmeanexp_with_se(&[-100.0, -100.0, -100.0, f64::NEG_INFINITY]);
        assert!((v - (-100.0 + 0.75_f64.ln())).abs() < 1e-12, "v={v}");
        assert!((s - 0.3041).abs() < 1e-3, "s={s}");
        // One finite + three -inf: logmeanexp is finite, jackknife SE is NaN.
        let (v, s) = logmeanexp_with_se(&[-100.0, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY]);
        assert!((v - (-100.0 + 0.25_f64.ln())).abs() < 1e-12, "v={v}");
        assert!(s.is_nan(), "1 finite replicate gives undefined SE, got {s}");
    }

    #[test]
    fn replicate_ess_properties() {
        assert!((replicate_ess(&[-10.0, -10.0, -10.0, -10.0]) - 4.0).abs() < 1e-12);
        assert!((replicate_ess(&[-10.0, f64::NEG_INFINITY, f64::NEG_INFINITY]) - 1.0).abs() < 1e-12);
        assert!((replicate_ess(&[-10.0, -10.0, f64::NEG_INFINITY]) - 2.0).abs() < 1e-12);
        assert!(replicate_ess(&[]).is_nan());
        assert!(replicate_ess(&[f64::NEG_INFINITY, f64::NEG_INFINITY]).is_nan());
        assert!(replicate_ess(&[f64::NAN, -1.0]).is_nan());
    }

    #[test]
    fn combine_replicates_distinguishes_collapsed_from_failed() {
        use ReplicateOutcome::*;
        // All finite: loglik, SE, replicate SD, and ESS all present.
        let all_ok = combine_replicates(&[Ok(-100.0), Ok(-98.0)]);
        assert_eq!((all_ok.n_ok, all_ok.n_collapsed, all_ok.n_failed), (2, 0, 0));
        assert!(all_ok.loglik.unwrap().is_finite());
        assert!((all_ok.loglik_se.unwrap() - 1.0).abs() < 1e-12);
        assert!(all_ok.replicate_loglik_sd.unwrap().is_finite());
        assert!(all_ok.replicate_ess.unwrap() > 1.0 && all_ok.replicate_ess.unwrap() < 2.0);

        // 3 finite + 1 collapsed (valid zero likelihood): finite loglik, finite SE, no replicate SD, ESS = 3.
        let mixed = combine_replicates(&[Ok(-100.0), Ok(-100.0), Ok(-100.0), Collapsed]);
        assert_eq!((mixed.n_ok, mixed.n_collapsed, mixed.n_failed), (3, 1, 0));
        assert!((mixed.loglik.unwrap() - (-100.0 + 0.75_f64.ln())).abs() < 1e-12);
        assert!(mixed.loglik_se.unwrap().is_finite());
        assert_eq!(mixed.replicate_loglik_sd, None);
        assert!((mixed.replicate_ess.unwrap() - 3.0).abs() < 1e-12);

        // 1 finite + 3 collapsed: finite loglik, undefined SE (None), ESS = 1.
        let one_ok = combine_replicates(&[Ok(-100.0), Collapsed, Collapsed, Collapsed]);
        assert_eq!((one_ok.n_ok, one_ok.n_collapsed, one_ok.n_failed), (1, 3, 0));
        assert!((one_ok.loglik.unwrap() - (-100.0 + 0.25_f64.ln())).abs() < 1e-12);
        assert_eq!(one_ok.loglik_se, None);
        assert_eq!(one_ok.replicate_loglik_sd, None);
        assert!((one_ok.replicate_ess.unwrap() - 1.0).abs() < 1e-12);

        // All collapsed: loglik = Some(-inf), no SE/SD/ESS.
        let all_col = combine_replicates(&[Collapsed, Collapsed]);
        assert_eq!(all_col.loglik, Some(f64::NEG_INFINITY));
        assert_eq!((all_col.loglik_se, all_col.replicate_loglik_sd, all_col.replicate_ess), (None, None, None));

        // Any computational failure invalidates the combined estimate.
        let with_fail = combine_replicates(&[Ok(-100.0), Ok(-98.0), Failed]);
        assert_eq!((with_fail.n_ok, with_fail.n_collapsed, with_fail.n_failed), (2, 0, 1));
        assert_eq!(with_fail.loglik, None);
        assert_eq!((with_fail.loglik_se, with_fail.replicate_loglik_sd, with_fail.replicate_ess), (None, None, None));
    }

    #[test]
    fn betai_matches_closed_forms_and_symmetry() {
        for &x in &[0.0, 0.05, 0.25, 0.5, 0.73, 0.95, 1.0] {
            // Beta(1, 1) = Uniform(0, 1): I_x(1, 1) = x
            assert!((betai(1.0, 1.0, x) - x).abs() < 1e-13, "x={x}");
            // Beta(2, 1): I_x(2, 1) = x^2
            assert!((betai(2.0, 1.0, x) - x * x).abs() < 1e-13, "x={x}");
            // Beta(1, 2): I_x(1, 2) = 1 - (1 - x)^2
            assert!((betai(1.0, 2.0, x) - (1.0 - (1.0 - x).powi(2))).abs() < 1e-13, "x={x}");
            // Beta(2, 3): I_x(2, 3) = x^2 * (6 - 8x + 3x^2)
            let exact_2_3 = x * x * (6.0 - 8.0 * x + 3.0 * x * x);
            assert!((betai(2.0, 3.0, x) - exact_2_3).abs() < 1e-13, "x={x}");
            // Symmetry: I_x(a, b) + I_{1-x}(b, a) = 1
            assert!((betai(12.0, 8.0, x) + betai(8.0, 12.0, 1.0 - x) - 1.0).abs() < 1e-12, "x={x}");
        }
        assert!(betai(0.0, 1.0, 0.5).is_nan());
        assert!(betai(1.0, -1.0, 0.5).is_nan());
    }
}
