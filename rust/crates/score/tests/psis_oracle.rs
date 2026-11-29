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
    WhyNoEss,
};

/// Relative agreement required between the port and the R reference, for
/// every quantity compared. The module doc gives the argument.
const REL_TOL: f64 = 1e-12;

/// Which draws the reference smoothed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SmoothedOver {
    /// The draws of positive ratio, the zeros held at weight 0: camdl's
    /// reference.
    Positive,
    /// Every draw, zeros included: loo's `psis()` as written, recorded only
    /// to show what camdl does not compute.
    All,
}

/// One case of the fixture.
struct Case {
    name: String,
    smoothed_over: SmoothedOver,
    s: usize,
    n_zero_ratio: usize,
    n_smoothed: usize,
    n_chains: usize,
    chain_id: Vec<ChainIndex>,
    log_ratios: Vec<f64>,
    ess_mean: Option<f64>,
    /// The path of posterior's `.ess`; `Ok(())` for an estimate.
    ess_path: Result<(), WhyNoEss>,
    r_eff: Option<f64>,
    tail_len: usize,
    pareto_k: f64,
    khat_threshold: f64,
    kish_ess: f64,
    psis_ess: Option<f64>,
    zero_ratio_weight: f64,
    log_weights: Vec<f64>,
    weights: Vec<f64>,
}

impl Case {
    /// The draws the reference smoothed, in input order.
    fn smoothed_draws(&self) -> Vec<usize> {
        (0..self.s)
            .filter(|&i| {
                self.smoothed_over == SmoothedOver::All || self.log_ratios[i] > f64::NEG_INFINITY
            })
            .collect()
    }
}

fn parse_f64(s: &str) -> f64 {
    s.parse().unwrap_or_else(|e| panic!("not a number {s:?}: {e}"))
}

fn parse_opt(s: &str) -> Option<f64> {
    (s != "NA").then(|| parse_f64(s))
}

/// The R script's name for a path of posterior's `.ess`.
fn parse_path(s: &str) -> Result<(), WhyNoEss> {
    match s {
        "estimate" => Ok(()),
        "too_few_iterations" => Err(WhyNoEss::TooFewIterations),
        "not_finite_or_constant" => Err(WhyNoEss::NotFiniteOrConstant),
        "short_split_chains" => Err(WhyNoEss::ShortSplitChains),
        "negative_lag_one_pair" => Err(WhyNoEss::NegativeLagOnePair),
        "capped" => Err(WhyNoEss::Capped),
        other => panic!("ess_path {other:?}"),
    }
}

fn parse_vec(s: &str) -> Vec<f64> {
    s.split(',').map(parse_f64).collect()
}

fn all_cases() -> Vec<Case> {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/psis_loo_ref.tsv");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header: Vec<&str> = lines.next().expect("header").split('\t').collect();
    let col = |name: &str| {
        header.iter().position(|h| *h == name).unwrap_or_else(|| panic!("no column {name}"))
    };
    let (c_case, c_over, c_s, c_nz, c_ns, c_nc, c_chain, c_lr) = (
        col("case"),
        col("smoothed_over"),
        col("s"),
        col("n_zero_ratio"),
        col("n_smoothed"),
        col("n_chains"),
        col("chain_id"),
        col("log_ratios"),
    );
    let (c_ess, c_reff, c_tail, c_k, c_thr) =
        (col("ess_mean"), col("r_eff"), col("tail_len"), col("pareto_k"), col("khat_threshold"));
    let (c_kish, c_psis_ess, c_zw, c_lw, c_w) = (
        col("kish_ess"),
        col("psis_ess"),
        col("zero_ratio_weight"),
        col("log_weights"),
        col("weights"),
    );
    let out: Vec<Case> = lines
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            assert_eq!(f.len(), header.len(), "malformed row: {}", &line[..60.min(line.len())]);
            Case {
                name: f[c_case].to_string(),
                smoothed_over: match f[c_over] {
                    "positive" => SmoothedOver::Positive,
                    "all" => SmoothedOver::All,
                    other => panic!("smoothed_over {other:?}"),
                },
                s: f[c_s].parse().unwrap(),
                n_zero_ratio: f[c_nz].parse().unwrap(),
                n_smoothed: f[c_ns].parse().unwrap(),
                n_chains: f[c_nc].parse().unwrap(),
                // loo's chain_id counts from 1; camdl's chain numbers from 0.
                chain_id: f[c_chain]
                    .split(',')
                    .map(|c| ChainIndex(c.parse::<usize>().unwrap() - 1))
                    .collect(),
                log_ratios: parse_vec(f[c_lr]),
                ess_mean: parse_opt(f[c_ess]),
                ess_path: parse_path(f[col("ess_path")]),
                r_eff: parse_opt(f[c_reff]),
                tail_len: f[c_tail].parse().unwrap(),
                pareto_k: parse_f64(f[c_k]),
                khat_threshold: parse_f64(f[c_thr]),
                kish_ess: parse_f64(f[c_kish]),
                psis_ess: parse_opt(f[c_psis_ess]),
                zero_ratio_weight: parse_f64(f[c_zw]),
                log_weights: parse_vec(f[c_lw]),
                weights: parse_vec(f[c_w]),
            }
        })
        .collect();
    for c in &out {
        assert_eq!(c.log_ratios.len(), c.s, "{}: log ratio count", c.name);
        assert_eq!(c.chain_id.len(), c.s, "{}: chain_id count", c.name);
        let zeros = c.log_ratios.iter().filter(|x| **x == f64::NEG_INFINITY).count();
        assert_eq!(zeros, c.n_zero_ratio, "{}: zero count", c.name);
        assert_eq!(c.smoothed_draws().len(), c.n_smoothed, "{}: smoothed count", c.name);
    }
    out
}

/// camdl's reference cases: loo's smoothing of the positive ratios.
fn cases() -> Vec<Case> {
    let out: Vec<Case> =
        all_cases().into_iter().filter(|c| c.smoothed_over == SmoothedOver::Positive).collect();
    assert!(out.len() >= 60, "fixture unexpectedly short: {} cases", out.len());
    out
}

/// The recorded runs of loo's `psis()` on every draw, zeros included.
fn loo_all_draws_cases() -> Vec<Case> {
    let out: Vec<Case> =
        all_cases().into_iter().filter(|c| c.smoothed_over == SmoothedOver::All).collect();
    assert_eq!(out.len(), 5, "loo-on-all-draws cases");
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
    if c.n_smoothed < 10 {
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
    for c in all_cases() {
        assert_eq!(tail_length(c.n_smoothed, c.r_eff), c.tail_len, "{}: tail length", c.name);
        assert_eq!(khat_threshold(c.n_smoothed), c.khat_threshold, "{}: threshold", c.name);
    }
}

/// The port of loo's smoothing on the draws each reference smoothed: the
/// positive ratios for camdl's cases, every draw for the recorded runs of
/// loo's `psis()` on all draws.
#[test]
fn psis_matches_loo() {
    let (mut worst_lw, mut worst_w, mut worst_k, mut worst_kish) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for c in all_cases() {
        let draws = c.smoothed_draws();
        let pick = |v: &[f64]| draws.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        let fit = psis(&pick(&c.log_ratios), c.tail_len)
            .unwrap_or_else(|e| panic!("{}: refused: {e:?}", c.name));
        assert_eq!(fit.tail_len(), c.tail_len, "{}: tail length", c.name);
        worst_k = worst_k.max(check(&c.name, "pareto_k", fit.pareto_k(), c.pareto_k));
        worst_lw = worst_lw.max(check_vec(
            &c.name,
            "log_weights",
            fit.log_weights(),
            &pick(&c.log_weights),
        ));
        let w = normalised_weights(fit.log_weights());
        worst_w = worst_w.max(check_vec(&c.name, "weights", &w, &pick(&c.weights)));
        let kish = 1.0 / w.iter().map(|x| x * x).sum::<f64>();
        worst_kish = worst_kish.max(check(&c.name, "kish_ess", kish, c.kish_ess));
    }
    eprintln!(
        "worst relative error: log_weights {worst_lw:e}, weights {worst_w:e}, \
         pareto_k {worst_k:e}, kish_ess {worst_kish:e}"
    );
}

/// The relative efficiency of the ratios over every draw, zeros entering as
/// 0, against posterior's `ess_mean` and loo's `relative_eff` of the same
/// values.
#[test]
fn ess_mean_and_relative_eff_match_posterior_and_loo() {
    let (mut worst_ess, mut worst_reff) = (0.0_f64, 0.0_f64);
    let (mut with_zeros, mut without_estimate) = (0, 0);
    for c in all_cases() {
        let chains = DrawChains::new(&c.chain_id).unwrap();
        let got = relative_eff(&c.log_ratios, &chains);
        assert_eq!(got.map(|_| ()), c.ess_path, "{}: path of the ESS", c.name);
        let got = got.ok();
        worst_reff = worst_reff.max(check_opt(&c.name, "r_eff", got, c.r_eff));
        let max = c.log_ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut columns: Vec<Vec<f64>> = vec![Vec::new(); c.n_chains];
        for (x, ch) in c.log_ratios.iter().zip(&c.chain_id) {
            columns[ch.0].push((x - max).exp());
        }
        let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        worst_ess = worst_ess.max(check_opt(&c.name, "ess_mean", ess_mean(&refs).posterior_value(), c.ess_mean));
        if c.n_zero_ratio > 0 {
            match c.r_eff {
                Some(_) => with_zeros += 1,
                None => without_estimate += 1,
            }
        }
        // Where posterior has an ESS and camdl reports no r_eff, posterior's
        // value is fixed by the number N of split-chain draws (S, less the
        // middle draws of odd chains): N / 2, or N log10 N where capped.
        let n_split = (c.n_chains * 2 * (c.s / c.n_chains / 2)) as f64;
        let fixed = match c.ess_path {
            Err(WhyNoEss::ShortSplitChains | WhyNoEss::NegativeLagOnePair) => Some(n_split / 2.0),
            Err(WhyNoEss::Capped) => Some(n_split * n_split.log10()),
            _ => None,
        };
        if let Some(want) = fixed {
            check(&c.name, "posterior's fixed ESS", c.ess_mean.expect("a value"), want);
        }
        let paths = |m: &score::psis::EssMean| m.estimate().map(|_| ());
        assert_eq!(paths(&ess_mean(&refs)), c.ess_path, "{}: path of ess_mean", c.name);
    }
    // The S = 200 rows with zeros, `r_eff` estimated; the S = 40 rows in
    // chains of ten and the S = 20 rows in chains of five, not estimable.
    assert!(with_zeros >= 15, "only {with_zeros} estimable cases with zeros");
    assert!(without_estimate >= 30, "only {without_estimate} short-chain cases with zeros");
    eprintln!("worst relative error: ess_mean {worst_ess:e}, r_eff {worst_reff:e}");
}

/// The public constructor on every camdl reference case, zeros included:
/// every draw of ratio zero has weight exactly 0, and the positive draws
/// have the weights, k̂, threshold and tail length of loo's `psis()` on the
/// positive ratios alone, with `r_eff`, Kish ESS, PSIS ESS and reliability
/// as the reference gives them.
#[test]
fn importance_weights_match_loo_on_the_positive_ratios() {
    let (mut worst_w, mut worst_ess, mut worst_k) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut n = 0;
    for c in cases() {
        let iw = ImportanceWeights::from_log_ratios(c.log_ratios.clone(), &c.chain_id)
            .unwrap_or_else(|e| panic!("{}: refused: {e:?}", c.name));
        assert_eq!(iw.log_ratios(), c.log_ratios.as_slice(), "{}: log ratios kept", c.name);
        for (i, (w, x)) in iw.weights().iter().zip(&c.log_ratios).enumerate() {
            if *x == f64::NEG_INFINITY {
                assert_eq!(w.to_bits(), 0.0_f64.to_bits(), "{}: zero-ratio draw {i} has weight {w:e}", c.name);
            }
        }
        worst_w = worst_w.max(check_vec(&c.name, "weights", iw.weights(), &c.weights));
        let d = iw.diagnostics();
        assert_eq!(
            (d.n_draws(), d.n_zero_ratio(), d.n_smoothed(), d.tail_len()),
            (c.s, c.n_zero_ratio, c.n_smoothed, c.tail_len),
            "{}: counts",
            c.name
        );
        check_opt(&c.name, "r_eff", d.r_eff(), c.r_eff);
        assert_eq!(d.r_eff_unavailable(), c.ess_path.err(), "{}: why no r_eff", c.name);
        worst_ess = worst_ess.max(check_opt(&c.name, "psis_ess", d.psis_ess(), c.psis_ess));
        worst_ess = worst_ess.max(check(&c.name, "kish_ess", d.kish_ess(), c.kish_ess));
        assert_eq!(d.threshold(), c.khat_threshold, "{}: threshold", c.name);
        match d.khat() {
            Some(k) => {
                assert!(c.n_smoothed >= 10, "{}: k̂ reported for fewer than ten", c.name);
                worst_k = worst_k.max(check(&c.name, "khat", k, c.pareto_k));
            }
            None => assert!(
                c.n_smoothed < 10 || c.pareto_k.is_infinite(),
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
    eprintln!("{n} cases; worst relative error: weights {worst_w:e}, k̂ {worst_k:e}, ess {worst_ess:e}");
}

/// The recorded runs of loo's `psis()` on all 200 draws: at 161 to 169 zeros
/// loo gives draws of ratio zero positive weight, nine of them 8.2% of it at
/// 169, and the port of loo's smoothing reproduces that (above, in
/// `psis_matches_loo`). camdl's weights for the same vectors give those
/// draws exactly 0 and equal the reference on the positive ratios.
#[test]
fn loo_on_all_draws_gives_zero_ratios_weight_and_camdl_does_not() {
    let positive = cases();
    for c in loo_all_draws_cases() {
        let zero: Vec<usize> = (0..c.s).filter(|&i| c.log_ratios[i] == f64::NEG_INFINITY).collect();
        let weighted = zero.iter().filter(|&&i| c.weights[i] > 0.0).count();
        let leaks = (161..=169).contains(&c.n_zero_ratio);
        assert_eq!(c.zero_ratio_weight > 0.0, leaks, "{}: loo's weight on zeros {}", c.name, c.zero_ratio_weight);
        let want = if leaks { c.n_zero_ratio - 160 } else { 0 };
        assert_eq!(weighted, want, "{}: zero-ratio draws loo weights", c.name);
        if c.n_zero_ratio == 169 {
            assert!((c.zero_ratio_weight - 0.0816).abs() < 1e-4, "{}: {}", c.name, c.zero_ratio_weight);
        }

        let iw = ImportanceWeights::from_log_ratios(c.log_ratios.clone(), &c.chain_id).unwrap();
        assert!(zero.iter().all(|&i| iw.weights()[i].to_bits() == 0.0_f64.to_bits()), "{}", c.name);
        let camdl = positive
            .iter()
            .find(|p| p.log_ratios == c.log_ratios)
            .unwrap_or_else(|| panic!("{}: no reference on the positive ratios", c.name));
        check_vec(&c.name, "weights", iw.weights(), &camdl.weights);
    }
}

/// Over 150 to 190 zeros of the S = 200 vector, the port of loo's smoothing
/// applied to every draw gives draws of ratio zero weight exactly at 161 to
/// 169 zeros, n₀ − 160 of them; `ImportanceWeights` gives none of them
/// weight at any n₀. The zeros are the n₀ draws of lowest ratio, as the R
/// script sets them, checked bit for bit against its vectors.
#[test]
fn the_leak_window_is_161_to_169_zeros_and_camdl_has_none() {
    let all = all_cases();
    let base = all.iter().find(|c| c.name == "zeros_s200_n0_0").expect("zeros_s200_n0_0");
    let mut order: Vec<usize> = (0..base.s).collect();
    order.sort_by(|&a, &b| base.log_ratios[a].total_cmp(&base.log_ratios[b]));
    let chains = DrawChains::new(&base.chain_id).unwrap();
    for n0 in 150..=190 {
        let mut lr = base.log_ratios.clone();
        for &i in &order[..n0] {
            lr[i] = f64::NEG_INFINITY;
        }
        if let Some(r) = all.iter().find(|c| c.name == format!("zeros_s200_n0_{n0}")) {
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&lr), bits(&r.log_ratios), "n0 = {n0}: vector differs from R's");
        }
        let zero: Vec<usize> = order[..n0].to_vec();

        let tail = tail_length(base.s, relative_eff(&lr, &chains).ok());
        let loo_all = normalised_weights(psis(&lr, tail).unwrap().log_weights());
        let weighted = zero.iter().filter(|&&i| loo_all[i] > 0.0).count();
        let want = if (161..=169).contains(&n0) { n0 - 160 } else { 0 };
        assert_eq!(weighted, want, "n0 = {n0}: zero-ratio draws loo's psis() weights");

        let iw = ImportanceWeights::from_log_ratios(lr, &base.chain_id).unwrap();
        assert!(
            zero.iter().all(|&i| iw.weights()[i].to_bits() == 0.0_f64.to_bits()),
            "n0 = {n0}: camdl gave a zero-ratio draw weight"
        );
        assert_eq!(iw.diagnostics().n_smoothed(), base.s - n0);
    }
}
