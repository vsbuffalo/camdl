//! Calibration of the relative efficiency that PSIS takes, on Markov chains
//! whose true relative efficiency is known.
//!
//! A draw θ comes from four AR(1) chains of 50 iterations with lag-one
//! correlation ρ, stationary at N(0, 1), and its importance ratio is the
//! likelihood of new rows, r(θ) = exp(−a (θ − 0.7)²). The relative efficiency
//! of the mean of the ratios is Var_iid(r̄) / Var_MCMC(r̄), the variance of
//! the mean of 200 independent ratios over that of 200 ratios of the chains.
//! The numerator is exact: under N(0, 1), E[rᵖ] = (1 + 2pa)^(−½)
//! exp(−p a c² / (1 + 2pa)) with c = 0.7. The denominator is the variance of
//! r̄ over 10 000 replicates, which has a relative standard error of about
//! √(2/10 000) ≈ 1.4%.
//!
//! [`relative_eff`] estimates it from the ESS of the ratios. The reciprocal
//! form, the ESS of exp(−log_ratios) that loo's documentation of `psis()`
//! names, is computed beside it. The medians over the replicates, measured
//! with this test's seed:
//!
//! | ρ   | a   | true  | ratios | reciprocals |
//! | --- | --- | ----- | ------ | ----------- |
//! | 0.8 | 0.5 | 0.175 | 0.184  | 0.472       |
//! | 0.8 | 3.0 | 0.257 | 0.305  | 1.087       |
//! | 0.5 | 3.0 | 0.618 | 0.716  | 1.091       |
//!
//! The ratio form overstates the true value by 5% to 19% at 50 iterations
//! per chain; the reciprocal form overstates it by a factor of 1.8 to 4.2.
//! The same design run in R with loo 2.10.1 (2000 replicates, the iid
//! variance from 2 × 10⁶ normal draws) gave true values 0.165, 0.269 and
//! 0.620, ratio-form medians 0.185, 0.309 and 0.714, and reciprocal medians
//! 0.472, 1.087 and 1.091. Where the likelihood falls off in θ faster than
//! the posterior, the reciprocal ratios are heavy-tailed, and their ESS
//! reads as near independence.
//!
//! The seed is fixed, so the test is deterministic, and it takes about 0.2 s
//! unoptimised, so it runs with the crate's other tests. It asserts the
//! ratio form within a factor of 1.25 of the true value and the reciprocal
//! form above it by a factor of 1.5 or more.

use score::convergence::ChainIndex;
use score::psis::{ess_mean, relative_eff, DrawChains};

const N_CHAINS: usize = 4;
const N_ITER: usize = 50;
const REPLICATES: usize = 10000;
const CENTRE: f64 = 0.7;

/// The largest factor by which the median estimate from the ratios may
/// differ from the true relative efficiency. The measured factors are 1.05
/// to 1.19 (module doc), so the bound is close to the worst of them.
const RATIO_FORM_FACTOR: f64 = 1.25;

/// The smallest factor by which the median estimate from the reciprocal
/// ratios overstates the true relative efficiency in every configuration
/// (1.8 to 4.2 measured).
const RECIPROCAL_OVERSTATEMENT: f64 = 1.5;

/// SplitMix64 (Steele, Lea and Flood 2014), enough for a calibration with a
/// fixed seed; the crate takes no random number generator as a dependency.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on (0, 1).
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Standard normal, by the Box–Muller transform (one of the pair).
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// Four AR(1) chains of 50 iterations, chain after chain, stationary at
/// N(0, 1).
fn ar1_chains(rng: &mut SplitMix64, rho: f64) -> Vec<f64> {
    let innovation_sd = (1.0 - rho * rho).sqrt();
    let mut theta = Vec::with_capacity(N_CHAINS * N_ITER);
    for _ in 0..N_CHAINS {
        let mut x = rng.normal();
        theta.push(x);
        for _ in 1..N_ITER {
            x = rho * x + innovation_sd * rng.normal();
            theta.push(x);
        }
    }
    theta
}

/// E[r(θ)ᵖ] for θ ~ N(0, 1) and r(θ) = exp(−a (θ − c)²).
fn ratio_moment(a: f64, p: f64) -> f64 {
    let b = 2.0 * p * a;
    (1.0 + b).powf(-0.5) * (-p * a * CENTRE * CENTRE / (1.0 + b)).exp()
}

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    let n = x.len();
    if n % 2 == 1 {
        x[n / 2]
    } else {
        0.5 * (x[n / 2 - 1] + x[n / 2])
    }
}

/// The relative efficiency of the reciprocal ratios, exp(−log_ratios),
/// scaled by their largest value, by chain.
fn reciprocal_form(log_ratios: &[f64]) -> Option<f64> {
    let lo = log_ratios.iter().copied().fold(f64::INFINITY, f64::min);
    let columns: Vec<Vec<f64>> = log_ratios.chunks(N_ITER).map(|c| c.iter().map(|x| (lo - x).exp()).collect()).collect();
    let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    Some(ess_mean(&refs).posterior_value()? / log_ratios.len() as f64)
}

#[test]
fn the_ratio_form_tracks_the_true_relative_efficiency_and_the_reciprocal_does_not() {
    let s = (N_CHAINS * N_ITER) as f64;
    let chain_of_draw: Vec<ChainIndex> = (0..N_CHAINS * N_ITER).map(|i| ChainIndex(i / N_ITER)).collect();
    let chains = DrawChains::new(&chain_of_draw).unwrap();
    let mut rng = SplitMix64(20261128);
    eprintln!("rho    a  true  ratio-form  reciprocal");
    for (rho, a) in [(0.8, 0.5), (0.8, 3.0), (0.5, 3.0)] {
        let var_iid_mean = (ratio_moment(a, 2.0) - ratio_moment(a, 1.0).powi(2)) / s;
        let mut means = Vec::with_capacity(REPLICATES);
        let mut ratio_form = Vec::with_capacity(REPLICATES);
        let mut reciprocal = Vec::with_capacity(REPLICATES);
        for _ in 0..REPLICATES {
            let log_ratios: Vec<f64> =
                ar1_chains(&mut rng, rho).iter().map(|t| -a * (t - CENTRE) * (t - CENTRE)).collect();
            means.push(log_ratios.iter().map(|x| x.exp()).sum::<f64>() / s);
            ratio_form.push(relative_eff(&log_ratios, &chains).expect("r_eff of 4 x 50 draws"));
            reciprocal.push(reciprocal_form(&log_ratios).expect("reciprocal r_eff"));
        }
        let m = means.iter().sum::<f64>() / REPLICATES as f64;
        let var_mcmc_mean =
            means.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (REPLICATES as f64 - 1.0);
        let truth = var_iid_mean / var_mcmc_mean;
        let (est, recip) = (median(ratio_form), median(reciprocal));
        eprintln!("{rho:.1}  {a:.1}  {truth:.3}  {est:.3}       {recip:.3}");
        assert!(
            est / truth <= RATIO_FORM_FACTOR && truth / est <= RATIO_FORM_FACTOR,
            "rho = {rho}, a = {a}: ratio form {est:.3} against true {truth:.3}"
        );
        assert!(
            recip / truth >= RECIPROCAL_OVERSTATEMENT,
            "rho = {rho}, a = {a}: reciprocal form {recip:.3} against true {truth:.3}"
        );
    }
}
