//! The numeric builders behind the bare chain-start rules.
//!
//! Three of the [`crate::fit::starts::Spread`] rules are drawn here, each
//! driven by [`StartDrawSpec`] (box + explicit or resolved [`StartScale`]):
//!
//! - **`uniform`** — every chain `0..N` draws uniformly on `spec.scale` within
//!   `spec.draw_bounds` from a per-`(rule, seed, param_name, chain_id,
//!   filter_attempt, check_attempt, off_end_attempt)` SHA-256 → ChaCha8 stream.
//! - **`uniform_unconstrained`** — Stan's initialization: an i.i.d. draw
//!   `z ~ Uniform(-2, 2)` on the unconstrained scale from the same keyed
//!   stream, squashed through the logistic sigmoid and mapped onto
//!   `spec.draw_bounds` on `spec.scale`, so a start never sits on a bound and
//!   the radius is bounds-independent.
//! - **`lhs`** — Latin-hypercube stratified sampling. Each parameter draws its
//!   stratum permutation and per-stratum jitters from a per-`(rule, seed,
//!   param_name, n_chains)` SHA-256 → ChaCha8 stream (shared bit-for-bit with
//!   `camdl design lhs`), so adding, removing, or reordering estimated
//!   parameters leaves shared parameters' starts bit-for-bit identical.
//!
//! The dispatcher that chooses among them, and the sourced rules
//! (`from_prior`, `from_posterior`, `from_mle`, `from_params`), is
//! [`crate::fit::chain_starts::draw_chain_starts`].

use std::collections::HashMap;

use sha2::{Digest, Sha256};
use sim::rng::StatefulRng;

use super::config_v2::StartScale;
use super::layout::EstimatedSpec;

/// Domain-separation prefix for keyed chain-start RNG streams.
///
/// Any change to this tag or the hash layout in [`start_rng`] changes every
/// keyed start draw and must be accompanied by a `fit_starts` identity bump
/// and regeneration of the committed known-answer fixtures.
pub(crate) const START_RNG_DOMAIN: &[u8] = b"camdl:chain_start:v1";

/// One estimated parameter's start-drawing specification, decoupled from its
/// search transform, written scalar `start`, model `ParamKind`, and position
/// in the model's parameter list (a drawn start is addressed by name).
#[derive(Debug, Clone)]
pub struct StartDrawSpec {
    pub name: String,
    /// Effective draw box: `[estimate.<p>] starts` if given, else resolved
    /// search `bounds`. Ends may be infinite if neither is finite (refused
    /// before box-spreading builders run).
    pub draw_bounds: (f64, f64),
    /// Effective draw scale (`Linear` or `Log`).
    pub scale: StartScale,
}

impl StartDrawSpec {
    /// Convert a search-domain [`EstimatedSpec`] to a [`StartDrawSpec`] using
    /// its search bounds and kind-derived scale (`Log` iff
    /// `transform.log_spaced()`, else `Linear`). Used by `camdl design lhs`
    /// and unit tests that do not supply a separate start box.
    pub(crate) fn from_estimated(spec: &EstimatedSpec) -> Self {
        StartDrawSpec {
            name: spec.name.clone(),
            draw_bounds: spec.bounds(),
            scale: if spec.transform.log_spaced() {
                StartScale::Log
            } else {
                StartScale::Linear
            },
        }
    }
}

/// Deterministic, compiler-independent RNG stream keyed solely by
/// `(rule_tag, seed, param_name, chain_id, filter_attempt, check_attempt, off_end_attempt)`.
pub(crate) fn start_rng(
    rule_tag: &str,
    seed: u64,
    param_name: &str,
    chain_id: usize,
    filter_attempt: usize,
    check_attempt: usize,
    off_end_attempt: usize,
) -> StatefulRng {
    let mut h = Sha256::new();
    h.update(START_RNG_DOMAIN);
    h.update((rule_tag.len() as u64).to_le_bytes());
    h.update(rule_tag.as_bytes());
    h.update(seed.to_le_bytes());
    h.update((param_name.len() as u64).to_le_bytes());
    h.update(param_name.as_bytes());
    h.update((chain_id as u64).to_le_bytes());
    h.update((filter_attempt as u64).to_le_bytes());
    h.update((check_attempt as u64).to_le_bytes());
    h.update((off_end_attempt as u64).to_le_bytes());
    let digest: [u8; 32] = h.finalize().into();
    StatefulRng::from_seed_bytes(digest)
}

/// Map a unit-interval coordinate `u ∈ [0, 1)` onto `[lo, hi]` on `scale`.
pub(crate) fn map_unit_to_box(lo: f64, hi: f64, scale: StartScale, u: f64) -> f64 {
    match scale {
        StartScale::Log => lo * (hi / lo).powf(u),
        StartScale::Linear => lo + u * (hi - lo),
    }
}

/// Map a unit-interval draw `u0 ∈ [0, 1)` through Stan's `Uniform(-2, 2)`
/// logistic squash and onto `[lo, hi]` on `scale`.
pub(crate) fn map_uniform_unconstrained(lo: f64, hi: f64, scale: StartScale, u0: f64) -> f64 {
    let z = (u0 * 2.0 - 1.0) * STAN_INIT_RADIUS;
    let u = 1.0 / (1.0 + (-z).exp());
    map_unit_to_box(lo, hi, scale, u)
}

/// Draw one parameter under `uniform` at the exact attempt triple.
pub(crate) fn draw_param_uniform(
    spec: &StartDrawSpec,
    seed: u64,
    chain_id: usize,
    filter_attempt: usize,
    check_attempt: usize,
    off_end_attempt: usize,
) -> f64 {
    let (lo, hi) = spec.draw_bounds;
    let mut rng = start_rng(
        "uniform", seed, &spec.name, chain_id, filter_attempt, check_attempt, off_end_attempt,
    );
    map_unit_to_box(lo, hi, spec.scale, rng.uniform())
}

/// Draw one parameter under `uniform_unconstrained` at the exact attempt triple.
pub(crate) fn draw_param_uniform_unconstrained(
    spec: &StartDrawSpec,
    seed: u64,
    chain_id: usize,
    filter_attempt: usize,
    check_attempt: usize,
    off_end_attempt: usize,
) -> f64 {
    let (lo, hi) = spec.draw_bounds;
    let mut rng = start_rng(
        "uniform_unconstrained",
        seed,
        &spec.name,
        chain_id,
        filter_attempt,
        check_attempt,
        off_end_attempt,
    );
    map_uniform_unconstrained(lo, hi, spec.scale, rng.uniform())
}

/// Latin-hypercube stratified starts, scale-aware via [`StartDrawSpec::scale`].
///
/// Algorithm (textbook stratified LHS):
/// 1. For each parameter dim d, draw a random permutation π_d of `[0..n_chains)`.
/// 2. For chain k, dim d: `u_{k,d} = (π_d[k] + jitter) / n_chains`, with
///    `jitter ~ Uniform(0, 1)` — a uniform draw within stratum k's cell.
/// 3. Map `u_{k,d}` to natural-scale θ via [`map_unit_to_box`]:
///    - [`StartScale::Log`] → exponential mapping `θ = lo · (hi/lo)^u`.
///      Equivalent to LHS in `[ln lo, ln hi]`.
///    - [`StartScale::Linear`] → linear `θ = lo + u · (hi - lo)`.
///
/// Each parameter draws its stratum permutation and per-stratum jitters from
/// its own keyed RNG stream `start_rng("lhs", seed, param_name, n_chains, 0, 0, 0)`,
/// so adding, removing, or reordering estimated parameters leaves every shared
/// parameter's column bit-for-bit identical at the same `(n_chains, seed)`.
/// `camdl design lhs` and `starts = "lhs"` share this builder.
pub(crate) fn build_lhs_chain_starts(
    base: &[StartDrawSpec],
    n_chains: usize,
    seed: u64,
) -> Vec<HashMap<String, f64>> {
    let mut rows: Vec<HashMap<String, f64>> = (0..n_chains)
        .map(|_| HashMap::with_capacity(base.len()))
        .collect();
    if n_chains == 0 {
        return rows;
    }

    for spec in base {
        let mut rng = start_rng("lhs", seed, &spec.name, n_chains, 0, 0, 0);
        let mut perm: Vec<usize> = (0..n_chains).collect();
        // Fisher-Yates using this parameter's keyed RNG stream.
        for i in (1..n_chains).rev() {
            let j = (rng.uniform() * (i as f64 + 1.0)).floor() as usize;
            perm.swap(i, j.min(i));
        }
        let (lo, hi) = spec.draw_bounds;
        for (k, &stratum) in perm.iter().enumerate() {
            let jitter = rng.uniform();
            let u = (stratum as f64 + jitter) / n_chains as f64;
            rows[k].insert(spec.name.clone(), map_unit_to_box(lo, hi, spec.scale, u));
        }
    }

    rows
}

/// Stan's default initialization radius on the unconstrained scale: each
/// chain draws `z ~ Uniform(-2, 2)` per parameter (Stan's `init_radius`,
/// mc-stan.org Reference Manual, "Initialization"). Not configurable.
pub(crate) const STAN_INIT_RADIUS: f64 = 2.0;

#[cfg(test)]
mod tests {
    use super::*;
    use sim::inference::types::Transform;

    fn ds(name: &str, lo: f64, hi: f64, scale: StartScale) -> StartDrawSpec {
        StartDrawSpec { name: name.into(), draw_bounds: (lo, hi), scale }
    }

    fn es(name: &str, lower: f64, upper: f64, transform: Transform) -> StartDrawSpec {
        let transform = match transform {
            Transform::Identity => Transform::for_domain(lower, upper, false).expect("domain"),
            t => t,
        };
        StartDrawSpec {
            name: name.into(),
            draw_bounds: transform.bounds(),
            scale: if transform.log_spaced() { StartScale::Log } else { StartScale::Linear },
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
        let spec = es("p", lo, hi, Transform::Identity);
        for c in 0..200 {
            let v = draw_param_uniform_unconstrained(&spec, 7, c, 0, 0, 0);
            assert!(v > band_lo - 1e-12 && v < band_hi + 1e-12,
                "start {v} escaped the σ(±2) interior band [{band_lo}, {band_hi}]");
            assert!(v > lo && v < hi, "start {v} on/outside bound [{lo}, {hi}]");
        }
    }

    #[test]
    fn uniform_unconstrained_log_param_stays_in_log_interior() {
        let spec = es("rate", 1e-5, 1e-2, Transform::for_domain(1e-5, 1e-2, true).expect("domain"));
        for c in 0..200 {
            let l = draw_param_uniform_unconstrained(&spec, 7, c, 0, 0, 0).log10();
            assert!(l > -4.65 && l < -2.35,
                "log10(start) = {l} escaped the σ(±2) log-interior [-4.64, -2.36]");
        }
    }

    #[test]
    fn uniform_unconstrained_deterministic_and_iid() {
        let a = es("a", 0.0, 1.0, Transform::Identity);
        let b = es("b", 1e-3, 1.0, Transform::for_domain(1e-3, 1.0, true).expect("domain"));
        for c in 0..16 {
            assert_eq!(
                draw_param_uniform_unconstrained(&a, 42, c, 0, 0, 0).to_bits(),
                draw_param_uniform_unconstrained(&a, 42, c, 0, 0, 0).to_bits(),
            );
            assert_eq!(
                draw_param_uniform_unconstrained(&b, 42, c, 0, 0, 0).to_bits(),
                draw_param_uniform_unconstrained(&b, 42, c, 0, 0, 0).to_bits(),
            );
        }
        assert_ne!(
            draw_param_uniform_unconstrained(&a, 42, 0, 0, 0, 0),
            draw_param_uniform_unconstrained(&a, 42, 1, 0, 0, 0),
        );
        assert_ne!(
            draw_param_uniform_unconstrained(&b, 42, 0, 0, 0, 0),
            draw_param_uniform_unconstrained(&b, 42, 1, 0, 0, 0),
        );
    }

    #[test]
    fn uniform_draws_every_chain_including_chain_zero() {
        let spec = ds("a", 0.0, 1.0, StartScale::Linear);
        let c0 = draw_param_uniform(&spec, 42, 0, 0, 0, 0);
        assert_ne!(c0, 0.5, "chain 0 is drawn, not pinned to a scalar");
        for c in 0..4 {
            let v = draw_param_uniform(&spec, 42, c, 0, 0, 0);
            assert!((0.0..=1.0).contains(&v));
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
                assert!(v >= spec.draw_bounds.0 && v <= spec.draw_bounds.1,
                    "{} out of bounds: {} not in [{}, {}]",
                    spec.name, v, spec.draw_bounds.0, spec.draw_bounds.1);
            }
        }
    }

    /// `build_lhs_chain_starts` is keyed by parameter name, so adding,
    /// removing, or reordering estimated parameters leaves every shared
    /// parameter's column bit-for-bit identical at the same `(n_chains, seed)`.
    #[test]
    fn lhs_is_keyed_by_parameter_name() {
        let two = vec![
            ds("beta", 0.05, 1.5, StartScale::Log),
            ds("rho", 0.1, 0.9, StartScale::Linear),
        ];
        let three_prefix = vec![
            ds("alpha", 0.01, 0.5, StartScale::Log),
            ds("beta", 0.05, 1.5, StartScale::Log),
            ds("rho", 0.1, 0.9, StartScale::Linear),
        ];
        let reordered = vec![
            ds("rho", 0.1, 0.9, StartScale::Linear),
            ds("beta", 0.05, 1.5, StartScale::Log),
        ];
        let s_two = build_lhs_chain_starts(&two, 8, 7);
        let s_three = build_lhs_chain_starts(&three_prefix, 8, 7);
        let s_reord = build_lhs_chain_starts(&reordered, 8, 7);
        for i in 0..8 {
            assert_eq!(s_two[i]["beta"].to_bits(), s_three[i]["beta"].to_bits(), "row {i} beta shifted when adding alpha");
            assert_eq!(s_two[i]["rho"].to_bits(), s_three[i]["rho"].to_bits(), "row {i} rho shifted when adding alpha");
            assert_eq!(s_two[i]["beta"].to_bits(), s_reord[i]["beta"].to_bits(), "row {i} beta shifted on reorder");
            assert_eq!(s_two[i]["rho"].to_bits(), s_reord[i]["rho"].to_bits(), "row {i} rho shifted on reorder");
        }
    }

    #[test]
    fn lhs_known_answer_pins() {
        let specs = vec![
            ds("beta", 0.05, 1.5, StartScale::Log),
            ds("rho", 0.1, 0.9, StartScale::Linear),
        ];
        let starts = build_lhs_chain_starts(&specs, 4, 7);
        let expected: [(u64, u64); 4] = [
            (0x3fbc3c3c607591b7, 0x3fea9adf4dbeda65),
            (0x3ff1eb5b65eef921, 0x3fc2fd65cf64e853),
            (0x3fcf3ab2a60f6aca, 0x3fe0dcdbf1c0c9c9),
            (0x3fd636c4f34c89c5, 0x3fda7e1b0803b380),
        ];
        for (i, (beta_bits, rho_bits)) in expected.iter().enumerate() {
            assert_eq!(starts[i]["beta"].to_bits(), *beta_bits, "LHS row {i} beta drifted");
            assert_eq!(starts[i]["rho"].to_bits(), *rho_bits, "LHS row {i} rho drifted");
        }
    }

    /// Relative tolerance for committed known-answer checks on mapped values
    /// that call `f64::powf` (log scale) or `f64::exp` (`uniform_unconstrained`
    /// sigmoid). The Rust standard library documents both as having
    /// platform- and version-dependent precision (`library/std/src/num/f64.rs`,
    /// "Unspecified precision"), so last-bit differences across platforms are
    /// expected; the underlying unit draw `u` is asserted bit-exact.
    const MAPPED_VALUE_REL_TOL: f64 = 1e-15;

    #[test]
    fn attempt_triples_produce_pairwise_distinct_streams() {
        let triples = [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 1, 0),
            (1, 0, 1),
            (0, 1, 1),
            (1, 1, 1),
            (2, 0, 0),
            (0, 2, 0),
            (0, 0, 2),
        ];
        for tag in ["uniform_unconstrained", "uniform", "from_prior"] {
            let mut seen = std::collections::HashSet::new();
            for &(f, c, e) in &triples {
                let bits = start_rng(tag, 7, "R0_term", 0, f, c, e).uniform().to_bits();
                assert!(
                    seen.insert(bits),
                    "{tag}: duplicate unit draw for attempt triple ({f}, {c}, {e})"
                );
            }
        }
    }

    #[test]
    fn known_answer_unit_draws_and_mapped_values() {
        // Pinned vectors for `start_rng` (`START_RNG_DOMAIN = "camdl:chain_start:v1"`).
        // Unit draws `u` and linear-box mappings are exact bit patterns on every
        // platform; log-box and sigmoid mappings are checked within
        // `MAPPED_VALUE_REL_TOL`.
        let vectors: [(&str, u64, &str, usize, usize, usize, usize, u64, u64, f64, f64, f64); 9] = [
            ("uniform_unconstrained", 1, "R0_term", 0, 0, 0, 0, 0x3fcd07e47dc3c0b8, 0x3fd20328324e4d16, 12.366577073810994, 0.30087513219412854, 13.123799001521421),
            ("uniform_unconstrained", 7, "R0_term", 0, 0, 0, 0, 0x3fd4f47b4fdb01c4, 0x3fd729fc3fe267d0, 15.818393447183412, 0.36717092103878846, 16.073603995348098),
            ("uniform_unconstrained", 7, "rho",     7, 0, 0, 0, 0x3fea4fa0db0dc2d5, 0x3fe83fb3e27168ab, 53.077811485651495, 0.7271661848822418,  48.33446885805704),
            ("uniform",               1, "R0_term", 0, 0, 0, 0, 0x3fdeba6ff8006180, 0x3fdefb8cc666b466, 22.983825161132156, 0.48411175129133655, 22.984413061090752),
            ("uniform",               7, "rho",     7, 0, 0, 0, 0x3fe2fe62d8db5c37, 0x3fe2651be0af7cf9, 30.334814847370364, 0.5739810770217832,  30.255013513467446),
            ("from_prior",            7, "R0_term", 0, 0, 0, 0, 0x3fcd286a317de0a0, 0x3fd2102a7a3259da, 12.396643041597363, 0.30147295610863234, 13.147815365382938),
            ("uniform_unconstrained", 7, "R0_term", 0, 1, 0, 0, 0x3fb88a325ef4a388, 0x3fc69dadbf950e37,  8.976634742013356, 0.23254329952318017, 10.64882314101477),
            ("uniform_unconstrained", 7, "R0_term", 0, 0, 1, 0, 0x3fe7105b0e54a415, 0x3fe5a6af3eaa1cde, 41.408696123636744, 0.6659525180952915,  40.08236166372313),
            ("uniform_unconstrained", 7, "R0_term", 0, 0, 0, 1, 0x3fb8d5f038847728, 0x3fc6bbf9b034fc77,  9.002053221850048, 0.2330553071025757,  10.665510799304665),
        ];
        for (rule, seed, name, cid, f, c, e, u_bits, lin_bits, exp_log, exp_uu_lin, exp_uu_log) in vectors {
            let u = start_rng(rule, seed, name, cid, f, c, e).uniform();
            assert_eq!(u.to_bits(), u_bits, "unit draw mismatch for ({rule}, {seed}, {name}, {cid}, {f}, {c}, {e})");
            let lin = map_unit_to_box(0.1, 0.9, StartScale::Linear, u);
            assert_eq!(lin.to_bits(), lin_bits, "linear map mismatch for ({rule}, {seed}, {name}, {cid}, {f}, {c}, {e})");
            let logv = map_unit_to_box(7.1, 82.0, StartScale::Log, u);
            let rel_log = (logv - exp_log).abs() / exp_log.abs();
            assert!(rel_log <= MAPPED_VALUE_REL_TOL, "log map rel err {rel_log} > {MAPPED_VALUE_REL_TOL}");
            let uu_lin = map_uniform_unconstrained(0.1, 0.9, StartScale::Linear, u);
            let rel_uu_lin = (uu_lin - exp_uu_lin).abs() / exp_uu_lin.abs();
            assert!(rel_uu_lin <= MAPPED_VALUE_REL_TOL, "uu_lin map rel err {rel_uu_lin} > {MAPPED_VALUE_REL_TOL}");
            let uu_log = map_uniform_unconstrained(7.1, 82.0, StartScale::Log, u);
            let rel_uu = (uu_log - exp_uu_log).abs() / exp_uu_log.abs();
            assert!(rel_uu <= MAPPED_VALUE_REL_TOL, "uu_log map rel err {rel_uu} > {MAPPED_VALUE_REL_TOL}");
        }
    }
}
