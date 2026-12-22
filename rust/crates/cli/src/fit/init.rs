//! The numeric builders behind the bare chain-start rules.
//!
//! Three of the [`crate::fit::starts::Spread`] rules are drawn here, each
//! transform-aware via the parameter's [`Transform`]:
//!
//! - **`uniform`** — every chain `0..N` draws uniformly within the
//!   natural-scale bounds. Unstratified, and linear even for a log-spaced
//!   parameter, so at low chain counts its starts clump near the upper end of
//!   a range that spans orders of magnitude.
//! - **`lhs`** — Latin-hypercube stratified sampling. For log-spaced
//!   parameters (`Transform::log_spaced`: a positive kind boxed with 0 < lo)
//!   LHS spans `[ln(lo), ln(hi)]` and exponentiates back, so one pass covers
//!   orders of magnitude rather than concentrating mass near `hi`; every
//!   other parameter spans `[lo, hi]` linearly. Stratification places one
//!   chain in each of `n_chains` equal slices of every parameter's range, so
//!   the chains together cover the box more evenly than independent draws
//!   and are more likely to start in each of several separated basins.
//! - **`uniform_unconstrained`** — Stan's initialization: an i.i.d. draw
//!   `z ~ Uniform(-2, 2)` on the unconstrained scale, squashed through the
//!   logistic sigmoid and mapped to the natural scale by the same seam LHS
//!   uses, so a start never sits on a bound and the radius is
//!   bounds-independent.
//!
//! The dispatcher that chooses among them, and the sourced rules
//! (`from_prior`, `from_posterior`, `from_mle`, `from_params`), is
//! [`crate::fit::chain_starts::draw_chain_starts`].

use std::collections::HashMap;

use sim::rng::StatefulRng;

use crate::util::derive_chain_seed;

use super::layout::EstimatedSpec;

/// Per-chain uniform random draw within natural-scale bounds, for every chain
/// `0..n_chains`.
pub(crate) fn build_uniform_chain_starts(
    base: &[EstimatedSpec],
    n_chains: usize,
    seed: u64,
) -> Vec<HashMap<String, f64>> {
    (0..n_chains).map(|chain_id| {
        let mut rng = StatefulRng::new(derive_chain_seed(seed, chain_id));
        base.iter().map(|spec| {
            let (lo, hi) = spec.bounds();
            let v = lo + rng.uniform() * (hi - lo);
            (spec.name.clone(), v)
        }).collect()
    }).collect()
}

/// Latin-hypercube stratified starts, scale-aware via `Transform`.
///
/// Algorithm (textbook stratified LHS):
/// 1. For each parameter dim d, draw a random permutation π_d of `[0..n_chains)`.
/// 2. For chain k, dim d: `u_{k,d} = (π_d[k] + jitter) / n_chains`, with
///    `jitter ~ Uniform(0, 1)` — a uniform draw within stratum k's cell.
/// 3. Map `u_{k,d}` to natural-scale θ via the parameter's transform:
///    - `Transform::log_spaced` → exponential mapping `θ = lo · (hi/lo)^u`.
///      Equivalent to LHS in `[ln lo, ln hi]`.
///    - Otherwise → linear `θ = lo + u · (hi - lo)`.
///
/// One RNG seeded from `seed` drives the permutations and the per-stratum
/// jitters, so adding a chain reshuffles every stratum assignment — the
/// price of stratification.
pub(crate) fn build_lhs_chain_starts(
    base: &[EstimatedSpec],
    n_chains: usize,
    seed: u64,
) -> Vec<HashMap<String, f64>> {
    let n_params = base.len();
    let mut rng = StatefulRng::new(seed ^ 0x1f5_beef_u64);

    // Step 1+2: per-dim permutation, jitter within each stratum.
    // u[chain_id][param_id] is the [0,1] LHS coordinate.
    let mut u: Vec<Vec<f64>> = vec![vec![0.0; n_params]; n_chains];
    for d in 0..n_params {
        let mut perm: Vec<usize> = (0..n_chains).collect();
        // Fisher-Yates using the same RNG (deterministic given seed).
        for i in (1..n_chains).rev() {
            let j = (rng.uniform() * (i as f64 + 1.0)).floor() as usize;
            perm.swap(i, j.min(i));
        }
        for k in 0..n_chains {
            let jitter = rng.uniform();
            u[k][d] = (perm[k] as f64 + jitter) / n_chains as f64;
        }
    }

    // Step 3: map [0,1] LHS coord to natural-scale θ per Transform.
    (0..n_chains).map(|chain_id| {
        base.iter().enumerate().map(|(d, spec)| {
            (spec.name.clone(), lhs_map_to_natural(spec, u[chain_id][d]))
        }).collect()
    }).collect()
}

/// Stan's default initialization radius on the unconstrained scale: each
/// chain draws `z ~ Uniform(-2, 2)` per parameter (Stan's `init_radius`,
/// mc-stan.org Reference Manual, "Initialization"). Not configurable.
pub(crate) const STAN_INIT_RADIUS: f64 = 2.0;

/// Stan-style starts: i.i.d. `z ~ Uniform(-R, R)` on the unconstrained
/// scale, squashed to the open unit interval `u = σ(z)` and mapped to
/// natural scale through the same transform-aware seam as LHS
/// ([`lhs_map_to_natural`]).
pub(crate) fn build_uniform_unconstrained_chain_starts(
    base: &[EstimatedSpec],
    n_chains: usize,
    seed: u64,
) -> Vec<HashMap<String, f64>> {
    (0..n_chains).map(|chain_id| {
        let mut rng = StatefulRng::new(derive_chain_seed(seed, chain_id));
        base.iter().map(|spec| {
            // σ(z) lands in the open interior of [0, 1], so the mapped start
            // is off both bounds whatever the width of [lo, hi].
            let z = (rng.uniform() * 2.0 - 1.0) * STAN_INIT_RADIUS;
            let u = 1.0 / (1.0 + (-z).exp());
            (spec.name.clone(), lhs_map_to_natural(spec, u))
        }).collect()
    }).collect()
}

/// Map a unit-interval coordinate `u ∈ [0, 1)` to the natural-scale parameter
/// value, respecting the parameter's transform.
fn lhs_map_to_natural(spec: &EstimatedSpec, u: f64) -> f64 {
    let (lo, hi) = spec.bounds();
    if spec.transform.log_spaced() {
        // Log space: θ = lo · (hi/lo)^u
        lo * (hi / lo).powf(u)
    } else {
        // Linear in [lo, hi]
        lo + u * (hi - lo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim::inference::types::Transform;

    fn domain_of(transform: Transform, lower: f64, upper: f64) -> Transform {
        match transform {
            Transform::Identity => Transform::for_domain(lower, upper, false).expect("domain"),
            t => t,
        }
    }

    fn es(name: &str, lower: f64, upper: f64, transform: Transform) -> EstimatedSpec {
        EstimatedSpec {
            name: name.into(),
            index: 0,
            transform: domain_of(transform, lower, upper),
            written_start: None,
        }
    }

    #[test]
    fn lhs_strata_cover_range_uniformly() {
        let base = vec![es("a", 0.0, 1.0, Transform::Identity)];
        let starts = build_lhs_chain_starts(&base, 100, 42);
        let values: Vec<f64> = starts.iter().map(|c| c["a"]).collect();

        let mut bin_counts = vec![0usize; 10];
        for &v in &values {
            let bin = ((v * 10.0) as usize).min(9);
            bin_counts[bin] += 1;
        }
        for &c in &bin_counts {
            assert!((8..=12).contains(&c), "LHS strata uneven: counts = {:?}", bin_counts);
        }
    }

    #[test]
    fn lhs_log_param_spans_orders_of_magnitude() {
        let base = vec![es("rate", 1e-5, 1e-2, Transform::for_domain(1e-5, 1e-2, true).expect("domain"))];
        let starts = build_lhs_chain_starts(&base, 50, 42);
        let values: Vec<f64> = starts.iter().map(|c| c["rate"]).collect();

        let log_vals: Vec<f64> = values.iter().map(|v| v.log10()).collect();
        let mean = log_vals.iter().sum::<f64>() / log_vals.len() as f64;
        assert!((mean - (-3.5)).abs() < 0.3, "log-LHS mean = {} (expected ~−3.5)", mean);

        let lo_count = values.iter().filter(|&&v| v < 1e-4).count();
        let hi_count = values.iter().filter(|&&v| v > 1e-3).count();
        assert!(lo_count >= 5 && hi_count >= 5,
            "log-LHS clusters: lo<1e-4={} hi>1e-3={}", lo_count, hi_count);
    }

    #[test]
    fn lhs_deterministic_given_seed() {
        let base = vec![
            es("a", 0.0, 1.0, Transform::Identity),
            es("b", 1e-3, 1.0, Transform::for_domain(1e-3, 1.0, true).expect("domain")),
        ];
        let s1 = build_lhs_chain_starts(&base, 16, 42);
        let s2 = build_lhs_chain_starts(&base, 16, 42);
        assert_eq!(s1, s2);
    }

    #[test]
    fn uniform_unconstrained_is_boundary_avoiding() {
        let (lo, hi) = (0.0_f64, 1.0_f64);
        let sig = |z: f64| 1.0 / (1.0 + (-z).exp());
        let band_lo = lo + (hi - lo) * sig(-STAN_INIT_RADIUS);
        let band_hi = lo + (hi - lo) * sig(STAN_INIT_RADIUS);
        let base = vec![es("p", lo, hi, Transform::Identity)];
        let starts = build_uniform_unconstrained_chain_starts(&base, 200, 7);
        for c in &starts {
            let v = c["p"];
            assert!(v > band_lo - 1e-12 && v < band_hi + 1e-12,
                "start {v} escaped the σ(±2) interior band [{band_lo}, {band_hi}]");
            assert!(v > lo && v < hi, "start {v} on/outside bound [{lo}, {hi}]");
        }
    }

    #[test]
    fn uniform_unconstrained_log_param_stays_in_log_interior() {
        let base = vec![es("rate", 1e-5, 1e-2, Transform::for_domain(1e-5, 1e-2, true).expect("domain"))];
        let starts = build_uniform_unconstrained_chain_starts(&base, 200, 7);
        for c in &starts {
            let l = c["rate"].log10();
            assert!(l > -4.65 && l < -2.35,
                "log10(start) = {l} escaped the σ(±2) log-interior [-4.64, -2.36]");
        }
    }

    #[test]
    fn uniform_unconstrained_deterministic_and_iid() {
        let base = vec![
            es("a", 0.0, 1.0, Transform::Identity),
            es("b", 1e-3, 1.0, Transform::for_domain(1e-3, 1.0, true).expect("domain")),
        ];
        let s1 = build_uniform_unconstrained_chain_starts(&base, 16, 42);
        let s2 = build_uniform_unconstrained_chain_starts(&base, 16, 42);
        assert_eq!(s1, s2);
        assert_ne!(s1[0]["a"], s1[1]["a"]);
        assert_ne!(s1[0]["b"], s1[1]["b"]);
    }

    #[test]
    fn uniform_draws_every_chain_including_chain_zero() {
        let mut spec = es("a", 0.0, 1.0, Transform::Identity);
        spec.written_start = Some(0.5);
        let base = vec![spec];
        let starts = build_uniform_chain_starts(&base, 4, 42);
        assert_ne!(starts[0]["a"], 0.5, "chain 0 is drawn, not pinned to written_start");
        for c in &starts {
            assert!(c["a"] >= 0.0 && c["a"] <= 1.0);
        }
    }

    #[test]
    fn lhs_different_seed_gives_different_draws() {
        let base = vec![es("a", 0.0, 1.0, Transform::Identity)];
        let s1 = build_lhs_chain_starts(&base, 16, 42);
        let s2 = build_lhs_chain_starts(&base, 16, 43);
        let differs = s1.iter().zip(s2.iter()).any(|(c1, c2)| c1["a"] != c2["a"]);
        assert!(differs, "LHS with different seeds returned identical draws");
    }

    #[test]
    fn lhs_within_bounds() {
        let base = vec![
            es("rate", 1e-5, 1.0, Transform::for_domain(1e-5, 1.0, true).expect("domain")),
            es("prob", 0.05, 0.95, Transform::Interval { lo: 0.05, hi: 0.95 }),
            es("real", -10.0, 10.0, Transform::Identity),
        ];
        let starts = build_lhs_chain_starts(&base, 32, 7);
        for chain in &starts {
            for spec in &base {
                let v = chain[&spec.name];
                assert!(v >= spec.bounds().0 && v <= spec.bounds().1,
                    "{} out of bounds: {} not in [{}, {}]",
                    spec.name, v, spec.bounds().0, spec.bounds().1);
            }
        }
    }
}
