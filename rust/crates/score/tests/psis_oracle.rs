//! `score::psis` and `score::importance` checked against loo 2.10.1 and
//! posterior 1.8.1 on the committed vectors of
//! `tests/fixtures/psis_loo_ref.tsv`, written by
//! `scripts/gen_psis_loo_fixture.R` (which documents every column). An
//! integration test because it reads the fixture from disk, which
//! `tests/source.rs` forbids under `src/`.
//!
//! Tolerance. The port runs the same algorithms as loo and posterior, in the
//! same order of operations, on the same IEEE-754 doubles, and on macOS the
//! same system libm evaluates `exp`, `ln_1p` and `exp_m1` for both. What can
//! differ is summation: posterior computes autocovariances by FFT where the
//! port sums lag products directly, and the port's log-sum-exp adds the
//! largest term inside the logarithm where matrixStats uses `log1p`. Each
//! contributes a few units in the last place. The largest amplification in
//! the computation is the profile log-likelihood of the Pareto fit, a tail
//! length (at most 200 here) times a logarithm, and log ratios of magnitude
//! up to about 10³, which turn an absolute error in a log weight into a
//! relative error in a weight. Together these bound the expected disagreement
//! near 1e-13. `REL_TOL` = 1e-12 leaves an order of magnitude above that, and
//! stays far below the effect of any change of rule: replacing the plotting
//! positions (i − 0.5)/M by i/(M + 1), or dropping the weakly informative
//! prior, moves k̂ in the second decimal place.

use score::convergence::ChainIndex;
use score::importance::{ImportanceWeights, Reliability, WhyUnreliable};
use score::psis::{
    ess_mean, khat_threshold, normalised_weights, psis, relative_eff, tail_length, DrawChains,
};

/// Relative agreement required between the port and the R reference, for
/// every quantity compared. The module doc gives the argument.
const REL_TOL: f64 = 1e-12;

/// One case of the fixture.
struct Case {
    name: String,
    s: usize,
    n_chains: usize,
    chain_id: Vec<ChainIndex>,
    log_ratios: Vec<f64>,
    ess_mean: Option<f64>,
    r_eff: Option<f64>,
    tail_len: usize,
    pareto_k: f64,
    khat_threshold: f64,
    kish_ess: f64,
    psis_ess: Option<f64>,
    log_weights: Vec<f64>,
    weights: Vec<f64>,
}

fn parse_f64(s: &str) -> f64 {
    s.parse().unwrap_or_else(|e| panic!("not a number {s:?}: {e}"))
}

fn parse_opt(s: &str) -> Option<f64> {
    (s != "NA").then(|| parse_f64(s))
}

fn parse_vec(s: &str) -> Vec<f64> {
    s.split(',').map(parse_f64).collect()
}

fn cases() -> Vec<Case> {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/psis_loo_ref.tsv");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header: Vec<&str> = lines.next().expect("header").split('\t').collect();
    let col = |name: &str| {
        header.iter().position(|h| *h == name).unwrap_or_else(|| panic!("no column {name}"))
    };
    let (c_case, c_s, c_nc, c_chain, c_lr) =
        (col("case"), col("s"), col("n_chains"), col("chain_id"), col("log_ratios"));
    let (c_ess, c_reff, c_tail, c_k, c_thr) =
        (col("ess_mean"), col("r_eff"), col("tail_len"), col("pareto_k"), col("khat_threshold"));
    let (c_kish, c_psis_ess, c_lw, c_w) =
        (col("kish_ess"), col("psis_ess"), col("log_weights"), col("weights"));
    let out: Vec<Case> = lines
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            assert_eq!(f.len(), header.len(), "malformed row: {}", &line[..60.min(line.len())]);
            Case {
                name: f[c_case].to_string(),
                s: f[c_s].parse().unwrap(),
                n_chains: f[c_nc].parse().unwrap(),
                // loo's chain_id counts from 1; camdl's chain numbers from 0.
                chain_id: f[c_chain]
                    .split(',')
                    .map(|c| ChainIndex(c.parse::<usize>().unwrap() - 1))
                    .collect(),
                log_ratios: parse_vec(f[c_lr]),
                ess_mean: parse_opt(f[c_ess]),
                r_eff: parse_opt(f[c_reff]),
                tail_len: f[c_tail].parse().unwrap(),
                pareto_k: parse_f64(f[c_k]),
                khat_threshold: parse_f64(f[c_thr]),
                kish_ess: parse_f64(f[c_kish]),
                psis_ess: parse_opt(f[c_psis_ess]),
                log_weights: parse_vec(f[c_lw]),
                weights: parse_vec(f[c_w]),
            }
        })
        .collect();
    assert!(out.len() >= 20, "fixture unexpectedly short: {} cases", out.len());
    for c in &out {
        assert_eq!(c.log_ratios.len(), c.s, "{}: log ratio count", c.name);
        assert_eq!(c.chain_id.len(), c.s, "{}: chain_id count", c.name);
    }
    out
}

/// The relative disagreement of `got` from `want`: 0 where they are equal
/// (both infinite of one sign included), infinite where only one is finite.
fn rel_err(got: f64, want: f64) -> f64 {
    if got == want {
        0.0
    } else if !got.is_finite() || !want.is_finite() {
        f64::INFINITY
    } else {
        (got - want).abs() / want.abs().max(f64::MIN_POSITIVE)
    }
}

/// Asserts agreement within `REL_TOL` and returns the disagreement, so each
/// test can report its worst case.
fn check(case: &str, what: &str, got: f64, want: f64) -> f64 {
    let e = rel_err(got, want);
    assert!(e <= REL_TOL, "{case}: {what}: port {got:e}, R {want:e}, relative error {e:e}");
    e
}

/// [`check`] for a value that is absent (`NA` in R) in some cases: both
/// absent agrees, one absent fails.
fn check_opt(case: &str, what: &str, got: Option<f64>, want: Option<f64>) -> f64 {
    match (got, want) {
        (Some(g), Some(w)) => check(case, what, g, w),
        (None, None) => 0.0,
        (g, w) => panic!("{case}: {what}: port {g:?}, R {w:?}"),
    }
}

fn check_vec(case: &str, what: &str, got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "{case}: {what}: length");
    got.iter()
        .zip(want)
        .enumerate()
        .map(|(i, (g, w))| check(case, &format!("{what}[{i}]"), *g, *w))
        .fold(0.0, f64::max)
}

/// The reasons the reference values give for weights to be unreliable, in
/// the order `ImportanceWeights` reports them.
fn expected_reasons(c: &Case) -> Vec<WhyUnreliable> {
    let mut why = Vec::new();
    if c.s < 10 {
        why.push(WhyUnreliable::FewerThanTenDraws);
    } else if c.pareto_k.is_infinite() {
        why.push(WhyUnreliable::KhatNotEstimable);
    } else if c.pareto_k > c.khat_threshold {
        why.push(WhyUnreliable::KhatAboveThreshold);
    }
    if c.r_eff.is_none() {
        why.push(WhyUnreliable::RelativeEfficiencyNotEstimable);
    }
    why
}

#[test]
fn tail_length_and_threshold_match_loo() {
    for c in cases() {
        assert_eq!(tail_length(c.s, c.r_eff), c.tail_len, "{}: tail length", c.name);
        assert_eq!(khat_threshold(c.s), c.khat_threshold, "{}: threshold", c.name);
    }
}

#[test]
fn psis_matches_loo() {
    let (mut worst_lw, mut worst_w, mut worst_k, mut worst_kish) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for c in cases() {
        let fit = psis(&c.log_ratios, c.tail_len)
            .unwrap_or_else(|e| panic!("{}: refused: {e:?}", c.name));
        assert_eq!(fit.tail_len(), c.tail_len, "{}: tail length", c.name);
        worst_k = worst_k.max(check(&c.name, "pareto_k", fit.pareto_k(), c.pareto_k));
        worst_lw = worst_lw.max(check_vec(&c.name, "log_weights", fit.log_weights(), &c.log_weights));
        let w = normalised_weights(fit.log_weights());
        worst_w = worst_w.max(check_vec(&c.name, "weights", &w, &c.weights));
        let kish = 1.0 / w.iter().map(|x| x * x).sum::<f64>();
        worst_kish = worst_kish.max(check(&c.name, "kish_ess", kish, c.kish_ess));
    }
    eprintln!(
        "worst relative error: log_weights {worst_lw:e}, weights {worst_w:e}, \
         pareto_k {worst_k:e}, kish_ess {worst_kish:e}"
    );
}

/// The relative efficiency of the ratios, zeros included as 0, against
/// posterior's `ess_mean` and loo's `relative_eff` of the same values.
#[test]
fn ess_mean_and_relative_eff_match_posterior_and_loo() {
    let (mut worst_ess, mut worst_reff) = (0.0_f64, 0.0_f64);
    for c in cases() {
        let chains = DrawChains::new(&c.chain_id).unwrap();
        let got = relative_eff(&c.log_ratios, &chains);
        worst_reff = worst_reff.max(check_opt(&c.name, "r_eff", got, c.r_eff));
        let max = c.log_ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut columns: Vec<Vec<f64>> = vec![Vec::new(); c.n_chains];
        for (x, ch) in c.log_ratios.iter().zip(&c.chain_id) {
            columns[ch.0].push((x - max).exp());
        }
        let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        worst_ess = worst_ess.max(check_opt(&c.name, "ess_mean", ess_mean(&refs), c.ess_mean));
    }
    eprintln!("worst relative error: ess_mean {worst_ess:e}, r_eff {worst_reff:e}");
}

/// The public constructor on every case loo accepts and camdl does too (all
/// ratios finite): the same weights, k̂, `r_eff`, Kish ESS and PSIS ESS as
/// the reference, and the reliability its values imply.
#[test]
fn importance_weights_match_loo_on_finite_cases() {
    let (mut worst_w, mut worst_ess) = (0.0_f64, 0.0_f64);
    let mut n = 0;
    for c in cases().into_iter().filter(|c| c.log_ratios.iter().all(|x| x.is_finite())) {
        let iw = ImportanceWeights::from_log_ratios(c.log_ratios.clone(), &c.chain_id)
            .unwrap_or_else(|e| panic!("{}: refused: {e:?}", c.name));
        assert_eq!(iw.log_ratios(), c.log_ratios.as_slice(), "{}: log ratios kept", c.name);
        worst_w = worst_w.max(check_vec(&c.name, "weights", iw.weights(), &c.weights));
        let d = iw.diagnostics();
        check_opt(&c.name, "r_eff", d.r_eff(), c.r_eff);
        worst_ess = worst_ess.max(check_opt(&c.name, "psis_ess", d.psis_ess(), c.psis_ess));
        worst_ess = worst_ess.max(check(&c.name, "kish_ess", d.kish_ess(), c.kish_ess));
        assert_eq!(d.threshold(), c.khat_threshold, "{}: threshold", c.name);
        let constant = c.log_ratios.iter().all(|x| *x == c.log_ratios[0]);
        match d.khat() {
            Some(k) => {
                assert!(c.s >= 10 && !constant, "{}: k̂ reported where it should not be", c.name);
                check(&c.name, "khat", k, c.pareto_k);
            }
            None => assert!(
                c.s < 10 || c.pareto_k.is_infinite(),
                "{}: k̂ withheld though loo estimated {}",
                c.name,
                c.pareto_k
            ),
        }
        let why = expected_reasons(&c);
        let want = if why.is_empty() { Reliability::Reliable } else { Reliability::Unreliable(why) };
        assert_eq!(d.reliability(), &want, "{}", c.name);
        n += 1;
    }
    assert!(n >= 20, "only {n} finite cases");
    eprintln!("worst relative error: weights {worst_w:e}, ess {worst_ess:e}");
}
