//! Cross-validate the per-chain effective sample size
//! [`sim::inference::pmmh::mcmc_ess`] against the R package `posterior` 1.7.0,
//! `ess_basic(matrix(x, ncol = 1), split = FALSE)`: the effective sample size
//! of one chain on the raw scale, with no splitting and no rank normalization.
//!
//! Both halves of the fixture are committed. `mcmc_ess_chains.tsv` holds the
//! draws both sides score and `mcmc_ess_posterior_ref.tsv` holds posterior's
//! value for each chain. Regenerate with
//! `Rscript scripts/gen_mcmc_ess_posterior_fixture.R`; CI never needs R.
//!
//! | case                    | what it pins                                      |
//! | ----------------------- | ------------------------------------------------- |
//! | `ar1_positive`          | positive autocorrelation, the ordinary case       |
//! | `ar1_slow`              | strong positive autocorrelation                   |
//! | `iid`                   | independent draws                                 |
//! | `ar1_negative`          | negative autocorrelation: ESS above the draw count |
//! | `ar1_strongly_negative` | the upper bound `n·log10(n)` applies              |
//! | `rwm_ties`              | exact repeats from rejected proposals             |
//! | `odd_draws`             | an odd draw count; the monotone correction applies |
//! | `seven_draws`           | the pairing loop takes one step                   |
//! | `four_draws`            | the pairing loop takes no step                    |
//! | `five_draws`            | the most draws for which it takes no step         |
//! | `three_draws`           | the fewest draws scored; the upper bound applies  |

use sim::inference::pmmh::mcmc_ess;
use std::collections::BTreeMap;

const CHAINS: &str = include_str!("fixtures/mcmc_ess_chains.tsv");
const REFERENCE: &str = include_str!("fixtures/mcmc_ess_posterior_ref.tsv");

fn rows(text: &'static str, header: &str) -> impl Iterator<Item = Vec<&'static str>> {
    let header = header.to_string();
    text.lines()
        .filter(move |l| !l.starts_with('#') && !l.trim().is_empty() && *l != header)
        .map(|l| l.split('\t').collect())
}

/// `case → draws`, in file order.
fn load_chains() -> BTreeMap<String, Vec<f64>> {
    let mut out: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for f in rows(CHAINS, "case\tdraw\tvalue") {
        assert_eq!(f.len(), 3, "expected 3 columns, got {f:?}");
        let chain = out.entry(f[0].to_string()).or_default();
        let draw: usize = f[1].parse().unwrap();
        assert_eq!(chain.len(), draw, "draws must arrive in file order");
        chain.push(f[2].parse().unwrap());
    }
    out
}

/// What posterior reported for one chain.
struct Reference {
    n_draws: usize,
    ess: f64,
    /// posterior warned that its upper bound `n·log10(n)` applied.
    capped: bool,
}

fn load_reference() -> BTreeMap<String, Reference> {
    let mut raw: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for f in rows(REFERENCE, "case\tstatistic\tvalue") {
        assert_eq!(f.len(), 3, "expected 3 columns, got {f:?}");
        raw.entry(f[0].to_string()).or_default().insert(f[1].to_string(), f[2].parse().unwrap());
    }
    raw.into_iter()
        .map(|(case, s)| {
            let r = Reference {
                n_draws: s["n_draws"] as usize,
                ess: s["ess"],
                capped: s["capped"] == 1.0,
            };
            (case, r)
        })
        .collect()
}

/// Relative agreement. posterior computes the autocovariances with a fast
/// Fourier transform and camdl sums them lag by lag, so the two differ in
/// rounding; `1e-9` is the tolerance `convergence_oracle.rs` uses for the same
/// comparison and is far below any difference a convention error produces.
fn assert_close(case: &str, got: f64, want: f64) {
    let rel = (got - want).abs() / want.abs().max(1.0);
    assert!(rel < 1e-9, "{case}: mcmc_ess = {got}, posterior 1.7.0 = {want} (rel {rel:.3e})");
}

#[test]
fn mcmc_ess_matches_posterior_on_every_case() {
    let (chains, reference) = (load_chains(), load_reference());
    assert_eq!(chains.len(), 11, "the fixture holds eleven cases");
    for (case, draws) in &chains {
        let want = &reference[case];
        assert_eq!(draws.len(), want.n_draws, "{case}: draw count");
        assert_close(case, mcmc_ess(draws), want.ess);
    }
}

/// A negatively autocorrelated chain is worth more than its draw count, and
/// the function reports that (gh#1361). The fixture premise is checked first:
/// posterior's own value is above the draw count and under its upper bound, so
/// this case tests the estimator and not the bound.
#[test]
fn negative_autocorrelation_gives_more_than_the_draw_count() {
    let (chains, reference) = (load_chains(), load_reference());
    let want = &reference["ar1_negative"];
    let n = want.n_draws as f64;
    assert!(want.ess > 1.5 * n && !want.capped,
        "fixture premise: posterior reports {} from {n} draws, uncapped", want.ess);
    let got = mcmc_ess(&chains["ar1_negative"]);
    assert!(got > 1.5 * n, "mcmc_ess = {got} from {n} draws");
    assert_close("ar1_negative", got, want.ess);
}

/// The estimate is bounded above at `n·log10(n)`, the bound posterior and
/// Stan apply. The fixture must reach the bound for this to test anything.
#[test]
fn the_estimate_is_bounded_above_at_n_log10_n() {
    let (chains, reference) = (load_chains(), load_reference());
    let want = &reference["ar1_strongly_negative"];
    assert!(want.capped, "fixture premise: posterior reported that its bound applied");
    let n = want.n_draws as f64;
    assert_close("ar1_strongly_negative", want.ess, n * n.log10());
    assert_close("ar1_strongly_negative", mcmc_ess(&chains["ar1_strongly_negative"]), n * n.log10());
}

/// With five or fewer draws the pairing loop takes no step and the estimated
/// autocorrelation time is 2, so the value is `n/2` whatever the draws are. At
/// three draws the upper bound `3·log10(3)` is below `3/2` and applies.
/// posterior's values on the fixture's chains come first; two unlike chains
/// of each length then give the same number.
#[test]
fn three_to_five_draws_give_a_value_that_does_not_depend_on_the_draws() {
    let (chains, reference) = (load_chains(), load_reference());
    let bound_at_three = 3.0 * 3.0_f64.log10();
    for (case, want) in [("three_draws", bound_at_three), ("four_draws", 2.0), ("five_draws", 2.5)] {
        let r = &reference[case];
        assert_close(case, r.ess, want);
        assert_eq!(r.capped, case == "three_draws", "{case}: whether posterior's bound applied");
        assert_close(case, mcmc_ess(&chains[case]), r.ess);
        let n = r.n_draws;
        let rising: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let alternating: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        assert_close(case, mcmc_ess(&rising), want);
        assert_close(case, mcmc_ess(&alternating), want);
    }
}

/// Inputs for which posterior returns `NA` have camdl's own values: a constant
/// chain is one effective draw, and a chain too short for the estimator is
/// worth its draw count.
#[test]
fn inputs_posterior_declines_have_stated_values() {
    assert_eq!(mcmc_ess(&[5.0; 100]), 1.0);
    assert_eq!(mcmc_ess(&[]), 0.0);
    assert_eq!(mcmc_ess(&[1.0, 2.0]), 2.0);
}
