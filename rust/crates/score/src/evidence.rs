//! Evidence formatting — decibans alongside nats for model-comparison output.
//!
//! The rationale is
//! `docs/dev/proposals/archive/pre-alpha/2026-04-23-evidence-in-decibans.md`:
//! model-comparison output displays
//! log-likelihood *differences* in decibans (dB, base-10 log-likelihood ratio
//! × 10) with the Jeffreys qualitative label, alongside the raw nats. This
//! captures the "evidence scale" framing Turing + Good + Jeffreys developed
//! and that Kass & Raftery (1995) use, while preserving nats as the primary
//! machine-readable unit for interop with pomp / Stan / NumPyro pipelines.
//!
//! Rule: dB appears only for *differences* between log-likelihoods (where the
//! Jacobian cancels and the value is a scale-free log-likelihood ratio), not
//! for raw absolute log-likelihoods (whose additive constant is arbitrary).
//!
//! Second rule: a tier is attached only to a difference that exceeds twice its
//! paired standard error ([`within_noise`]). The scale calibrates *magnitude*
//! and knows nothing about *resolution*, so an ungated tier can name a
//! magnitude the data cannot resolve — the same 6 nats reads "strong" whether
//! its se(Δ) is 0.3 or 30.
//!
//! Evidence scale (labels and thresholds). Attribution is split, and the
//! split matters — do not move labels without updating the citations:
//!
//!   0 – 5 dB    indeterminate   (odds 1:1 to 3:1)
//!   5 – 10 dB   substantial     (odds 3:1 to 10:1)
//!   10 – 15 dB  strong          (odds 10:1 to ~30:1)
//!   15 – 20 dB  very strong     (odds ~30:1 to 100:1)
//!   20 – 40 dB  decisive        (odds 100:1 to 10⁴:1)
//!   40+ dB      overwhelming    (odds > 10⁴:1)
//!
//! Tiers 1–5 (0/5/10/15/20 dB breakpoints) are **Jeffreys 1961**,
//! *Theory of Probability*, Appendix B. The Jeffreys original has
//! five tiers and the top one ("decisive") is unbounded: anything
//! above 20 dB is "decisive" in the historical scale.
//!
//! The 20–40 dB / 40+ dB split of Jeffreys' unbounded top tier into
//! "decisive" and "overwhelming" is a **camdl pedagogical
//! extension**, not Jeffreys' or anyone else's. The motivation is
//! that epi model comparisons on multi-year weekly data routinely
//! produce log-likelihood differences in the thousands of decibans —
//! Jeffreys' "decisive, 20 dB and up" qualitatively collapses the
//! "borderline significant" regime with the "10^150 times more
//! likely" regime, which teaches nothing about relative magnitude.
//! The 40 dB break is where cross-validation evidence ratios start
//! exceeding 10⁴:1 (log₁₀ BF > 4), which for typical epi likelihood
//! surfaces marks the point where "you have to work hard to
//! dismiss this" becomes "even an adversarial reviewer can't
//! reasonably dismiss this."
//!
//! Good (1950), *Probability and the Weighing of Evidence*, is the
//! primary source for decibans as a unit and the weight-of-evidence
//! framing; Jaynes (*Probability Theory: The Logic of Science*,
//! ch. 4) uses decibans extensively but does **not** publish a
//! labeled tier scale. Any attribution of "overwhelming" to Jaynes
//! is incorrect — the tier is camdl's own extension of Jeffreys.
//!
//! Kass & Raftery (1995, JASA) is the modern alternative: four
//! tiers at 2 ln(BF) thresholds of 2/6/10, which correspond to
//! 4.3/13.0/21.7 dB — not 5-dB boundaries, so the two scales are
//! not interchangeable without conversion.

use crate::trace::PrequentialTrace;

/// Nats → decibans: 1 nat ≈ 4.342944819 dB.
pub const NATS_TO_DB: f64 = 10.0 / std::f64::consts::LN_10;

/// Jeffreys qualitative label for an evidence magnitude in decibans. The
/// input is the *signed* Δlog-lik in dB; the label describes the magnitude,
/// and the caller decides whether to prefix with "for" / "against" based on
/// the sign.
pub fn jeffreys_label(db: f64) -> &'static str {
    let m = db.abs();
    if      m <  5.0 { "indeterminate"  }
    else if m < 10.0 { "substantial"    }
    else if m < 15.0 { "strong"         }
    else if m < 20.0 { "very strong"    }
    else if m < 40.0 { "decisive"       }
    else             { "overwhelming"   }
}

/// The Newey–West bandwidth used for the HAC `se(Δ)`:
/// `L = floor(4·(T/100)^(2/9))`, the Bartlett-kernel truncation rule that
/// `sandwich` 3.1-3 (`R/vcovHAC.R`, `bwNeweyWest`) attributes to Newey & West
/// (1994, Rev. Econ. Stud. 61(4):631–653, Table II C). `sandwich` uses this
/// rule only as the pilot truncation inside `bwNeweyWest`; the default lag of
/// its `NeweyWest` is the data-dependent `floor(bwNeweyWest(x))`. The fixed
/// rule is camdl's choice. Pinned as a constant rule, and pinned in the
/// committed oracle fixture, so a future "improvement" cannot silently
/// change reported SEs.
pub fn newey_west_lag(t: usize) -> usize {
    if t == 0 {
        return 0;
    }
    (4.0 * (t as f64 / 100.0).powf(2.0 / 9.0)).floor() as usize
}

/// Newey–West (Bartlett-kernel) long-run standard error of the sum of a
/// loss-differential series (Diebold & Mariano 1995; Newey & West 1987):
///
///   σ²_NW = γ̂₀ + 2 Σ_{k=1..L} (1 − k/(L+1)) γ̂_k,   se(Σd) = √(T·σ²_NW)
///
/// with the biased (1/T) sample autocovariances `γ̂_k` and the lag from
/// [`newey_west_lag`]. Loss differentials are autocorrelated exactly when
/// a model is misspecified — the interesting case — which makes the iid
/// paired SE anti-conservative; the Bartlett weights keep the estimate
/// positive semi-definite. At `L = 0` this reduces to the iid SE with the
/// biased variance. Matches `sandwich::lrvar(type = "Newey-West",
/// prewhite = FALSE, adjust = FALSE)` up to the mean-vs-sum scaling
/// (lrvar returns σ²_NW/T, the variance of the mean).
pub fn newey_west_se_of_sum(d: &[f64]) -> f64 {
    let t = d.len();
    if t < 2 {
        return 0.0;
    }
    let tf = t as f64;
    let mean = d.iter().sum::<f64>() / tf;
    let centered: Vec<f64> = d.iter().map(|x| x - mean).collect();
    let gamma = |k: usize| -> f64 {
        centered[..t - k].iter().zip(&centered[k..])
            .map(|(a, b)| a * b).sum::<f64>() / tf
    };
    let lag = newey_west_lag(t).min(t - 1);
    let mut var = gamma(0);
    for k in 1..=lag {
        let w = 1.0 - k as f64 / (lag as f64 + 1.0);
        var += 2.0 * w * gamma(k);
    }
    // The Bartlett kernel guarantees σ²_NW ≥ 0 for the full-lag window,
    // but truncation can leave float dust below zero; clamp.
    (tf * var.max(0.0)).sqrt()
}

/// The Harvey–Leybourne–Newbold (1997) small-sample factor for the
/// Diebold–Mariano statistic at forecast horizon `h = 1`:
/// `c = √((T + 1 − 2h + h(h−1)/T)/T) = √((T−1)/T)`. The corrected
/// statistic is `DM·c` — equivalently, divide the SE by `c` — and the
/// reference distribution is `t_{T−1}` rather than the normal.
pub fn hln_factor(t: usize) -> f64 {
    if t < 2 {
        return 1.0;
    }
    ((t as f64 - 1.0) / t as f64).sqrt()
}

/// Sample lag-1 autocorrelation of `d` (mean-centred, denominator
/// `Σ(d−d̄)²`) — the printed serial-dependence diagnostic beside the HAC
/// `se(Δ)`. NaN for fewer than 3 points or a constant series.
pub fn lag1_autocorrelation(d: &[f64]) -> f64 {
    let t = d.len();
    if t < 3 {
        return f64::NAN;
    }
    let mean = d.iter().sum::<f64>() / t as f64;
    let centered: Vec<f64> = d.iter().map(|x| x - mean).collect();
    let denom: f64 = centered.iter().map(|x| x * x).sum();
    if denom == 0.0 {
        return f64::NAN;
    }
    centered[..t - 1].iter().zip(&centered[1..])
        .map(|(a, b)| a * b).sum::<f64>() / denom
}

/// Is a paired difference inside its own noise band, `|Δ| < 2·se(Δ)`?
///
/// `Δelpd` is a sum over the scored observations and `se(Δ)` is the paired
/// standard error of that sum, so `|Δ| < 2·se` says the difference is smaller
/// than the observation-to-observation scatter it was built from. A Jeffreys
/// word on such a difference reports a magnitude the data cannot resolve — the
/// tier is computed from `Δ` alone and knows nothing about its spread, so
/// without this gate a Δ of 6 nats reads "strong" whether its se is 0.3 or 30.
///
/// The two-SE cut is the conventional descriptive band, not a test: `se(Δ)`
/// itself rests on a normal approximation that is unreliable at small `T` and
/// when the models are similar (Sivula, Magnusson & Vehtari, arXiv:2008.10296).
/// It is used here only to decline to label, never to declare a winner.
///
/// A non-finite or zero `se` cannot establish a band, so it does not gate: the
/// answer is `false` and the tier is shown.
pub fn within_noise(delta_nats: f64, se_nats: f64) -> bool {
    se_nats.is_finite() && se_nats > 0.0 && delta_nats.abs() < 2.0 * se_nats
}

/// The filter-noise gate on the evidence verdict: with replicate derives,
/// each row's elpd carries a
/// Monte-Carlo SE from the particle filter's own randomness, and a `Δ`
/// within twice the pair's combined MC SE is evidence about the filters,
/// not the models — the PF log-likelihood estimator's noise (and its
/// model-dependent bias, Bérard–Del Moral–Doucet 2014) lives at exactly
/// this scale. `mc_se_delta` is `√(mc_a² + mc_b²)`; conservative under
/// common random numbers (shared seeds correlate the two errors, which
/// shrinks the true SE of the difference). `None` (no replicates) does
/// not gate. A non-finite `Some(mc)` (`NaN` or `+∞`, e.g., jackknife SE with
/// fewer than two finite replicates) means filter precision is undefined, so
/// the gate treats the difference as unresolvable (`true`) rather than
/// claiming model evidence.
pub fn within_filter_noise(delta_nats: f64, mc_se_delta: Option<f64>) -> bool {
    match mc_se_delta {
        Some(mc) => !mc.is_finite() || (mc > 0.0 && delta_nats.abs() < 2.0 * mc),
        None => false,
    }
}

/// The machine-readable evidence label for a Δlog-lik (nats), its paired
/// standard error, and (with replicate derives) the pair's combined
/// Monte-Carlo SE: `within_noise` when [`within_noise`] holds,
/// `within_filter_noise` when only the MC gate trips, else the magnitude
/// tier from [`jeffreys_label`] (direction is carried by the sign of
/// `delta_elpd`, which is reported alongside).
pub fn evidence_label(delta_nats: f64, se_nats: f64, mc_se_delta: Option<f64>) -> &'static str {
    if within_noise(delta_nats, se_nats) {
        "within_noise"
    } else if within_filter_noise(delta_nats, mc_se_delta) {
        "within_filter_noise"
    } else {
        jeffreys_label(delta_nats * NATS_TO_DB)
    }
}

/// The display cell for a Δlog-lik (nats) and its paired standard error:
/// the difference in decibans, then what may honestly be said about it.
///
/// The dB number is always shown — it is just a unit change on `Δ`. The word
/// after it is gated on the SE: inside the noise band the cell says
/// `within noise` and no tier, because the tier would name a magnitude the
/// data cannot resolve.
///
/// Outside the band the cell carries direction explicitly via a `for` /
/// `against` suffix. Without it, `-32.3 dB, decisive` could be misread as
/// "decisive evidence supporting this model" when the negative sign means
/// decisive evidence *against* it (the baseline outscored it). The
/// "indeterminate" tier keeps no direction, because at that magnitude the
/// data do not pick a side.
///
/// Examples:
/// - `evidence_cell(+27.3, 1.0, None)` → `"+118.6 dB, overwhelming for"`
/// - `evidence_cell(-7.45, 0.5, None)` → `"-32.4 dB, decisive against"`
/// - `evidence_cell(+0.5, 1.0, None)`  → `"+2.2 dB, within noise"`
pub fn evidence_cell(delta_nats: f64, se_nats: f64, mc_se_delta: Option<f64>) -> String {
    if !delta_nats.is_finite() {
        return "—".into();
    }
    let db = delta_nats * NATS_TO_DB;
    if within_noise(delta_nats, se_nats) {
        return format!("{:+.1} dB, within noise", db);
    }
    if within_filter_noise(delta_nats, mc_se_delta) {
        return format!("{:+.1} dB, within filter noise", db);
    }
    let tag = jeffreys_label(db);
    let labeled = if tag == "indeterminate" {
        // Below the substantial-evidence threshold the data don't
        // pick a side, so adding "for"/"against" would dress up
        // noise as a direction.
        tag.to_string()
    } else if db > 0.0 {
        format!("{} for", tag)
    } else {
        format!("{} against", tag)
    };
    format!("{:+.1} dB, {}", db, labeled)
}

/// Paired Δ = sum_t (a_t − b_t); paired SE = the Newey–West HAC standard
/// error of that sum with the Harvey–Leybourne–Newbold small-sample
/// inflation (`docs/dev/proposals/2026-08-29-honest-predictive-evaluation.md`
/// §3.4).
///
/// Loss differentials are autocorrelated exactly when a model is
/// misspecified — the interesting case — so the iid `√(T·Var_t(d_t))` is
/// anti-conservative there. The Diebold–Mariano standard: a Bartlett
/// long-run variance at the fixed lag
/// (`evidence::newey_west_lag`), the SE divided by the HLN factor
/// `√((T−1)/T)`, with `t_{T−1}` as the reference distribution (stated in
/// the footnote; the evidence gate stays the descriptive 2·se band).
/// At lag 0 / no autocorrelation this is the iid SE with the biased
/// variance. Returns (delta, se) or (NaN, NaN) if horizons mismatch.
pub fn paired_delta(a: &PrequentialTrace, b: &PrequentialTrace) -> (f64, f64) {
    let diffs = match paired_diffs(a, b) {
        Some(d) => d,
        None => return (f64::NAN, f64::NAN),
    };
    let delta: f64 = diffs.iter().sum();
    let se = crate::evidence::newey_west_se_of_sum(&diffs)
        / crate::evidence::hln_factor(diffs.len());
    (delta, se)
}

/// The per-step loss differentials `d_t = a_t − b_t`, or `None` on a
/// horizon mismatch — the shared input of the paired SE and the lag-1
/// serial-dependence diagnostic.
pub fn paired_diffs(a: &PrequentialTrace, b: &PrequentialTrace) -> Option<Vec<f64>> {
    if a.n_scored() != b.n_scored() || a.n_scored() == 0 {
        return None;
    }
    Some(a.steps.iter().zip(&b.steps)
        .map(|(x, y)| x.log_score - y.log_score)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversion_factor_matches_10_over_ln10() {
        // 1 nat = 10 / ln(10) ≈ 4.342944819 dB.
        assert!((NATS_TO_DB - 4.342944819).abs() < 1e-9);
    }

    #[test]
    fn jeffreys_boundaries_symmetric() {
        // Each boundary is open on the lower side, closed on the upper:
        // < 5 → indeterminate; [5, 10) → substantial; etc.
        assert_eq!(jeffreys_label(0.0),     "indeterminate");
        assert_eq!(jeffreys_label(4.99),    "indeterminate");
        assert_eq!(jeffreys_label(5.0),     "substantial");
        assert_eq!(jeffreys_label(9.99),    "substantial");
        assert_eq!(jeffreys_label(10.0),    "strong");
        assert_eq!(jeffreys_label(14.99),   "strong");
        assert_eq!(jeffreys_label(15.0),    "very strong");
        assert_eq!(jeffreys_label(19.99),   "very strong");
        assert_eq!(jeffreys_label(20.0),    "decisive");
        assert_eq!(jeffreys_label(39.99),   "decisive");
        assert_eq!(jeffreys_label(40.0),    "overwhelming");
        assert_eq!(jeffreys_label(1000.0),  "overwhelming");
    }

    #[test]
    fn jeffreys_label_is_symmetric_in_sign() {
        // The label names magnitude only; the sign tells you which direction.
        for db in [6.0, 12.0, 17.0, 25.0, 50.0] {
            assert_eq!(jeffreys_label(db), jeffreys_label(-db),
                "label must be sign-symmetric at {} dB", db);
        }
    }

    /// The HAC SE's design properties, independent of the oracle: it
    /// exceeds the iid SE under positive autocorrelation (the
    /// anti-conservative case the estimator exists for) and reduces to the
    /// biased-variance iid SE at lag 0.
    #[test]
    fn newey_west_inflates_under_positive_autocorrelation() {
        // A strongly positively autocorrelated series (slow sine drift).
        let d: Vec<f64> = (0..80).map(|i| (i as f64 / 8.0).sin()).collect();
        let t = d.len() as f64;
        let mean = d.iter().sum::<f64>() / t;
        let iid_var = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (t - 1.0);
        let iid_se = (t * iid_var).sqrt();
        let nw_se = newey_west_se_of_sum(&d);
        assert!(nw_se > 1.5 * iid_se,
            "positive autocorrelation must inflate the HAC SE: nw = {nw_se}, iid = {iid_se}");
        // Tiny series, hand-computed: T = 2 → lag min(bw, T−1) = 1;
        // centered [−½, ½] gives γ̂₀ = ¼, γ̂₁ = −⅛, Bartlett weight ½:
        // σ² = ¼ + 2·½·(−⅛) = ⅛, se(Σd) = √(2·⅛) = ½.
        assert!((newey_west_se_of_sum(&[1.0, 2.0]) - 0.5).abs() < 1e-12);
    }

    /// The filter-noise gate. A Δ inside twice the pair's
    /// combined MC SE gets `within filter noise` — after the pairwise-SE
    /// gate (which wins when both trip), and only when replicates supplied
    /// an MC SE at all.
    #[test]
    fn filter_noise_gate_suppresses_the_verdict() {
        // Δ = 3 nats, tight pairwise se, but MC SE of 2 → filter noise.
        assert!(within_filter_noise(3.0, Some(2.0)));
        assert_eq!(evidence_label(3.0, 0.5, Some(2.0)), "within_filter_noise");
        assert!(evidence_cell(3.0, 0.5, Some(2.0)).contains("within filter noise"));
        // Small MC SE does not gate a large Δ.
        assert_eq!(evidence_label(3.0, 0.5, Some(0.1)), "strong");
        // No replication → no gate.
        assert!(!within_filter_noise(3.0, None));
        assert_eq!(evidence_label(3.0, 0.5, None), "strong");
        // The pairwise gate takes precedence when both trip.
        assert_eq!(evidence_label(3.0, 2.0, Some(2.0)), "within_noise");
        // Undefined MC SE (NaN) gates as unresolvable; zero MC SE (identical replicates) does not gate.
        assert!(within_filter_noise(3.0, Some(f64::NAN)));
        assert!(!within_filter_noise(3.0, Some(0.0)));
    }

    #[test]
    fn evidence_cell_positive_carries_for() {
        // Positive Δ → candidate model beats the baseline → "for".
        // se = 0.5 ⇒ the band is ±1.0 nats and 5.5 is well outside it.
        assert_eq!(evidence_cell(5.5, 0.5, None), "+23.9 dB, decisive for");
    }

    #[test]
    fn evidence_cell_negative_carries_against() {
        // Negative Δ → baseline beats the candidate → "against".
        // Without the suffix this reads "−32.3 dB, decisive", and a
        // reader could miss the sign and conclude the model was
        // preferred.
        let cell = evidence_cell(-7.45, 0.5, None);
        // -7.45 nats × 4.342944819 ≈ -32.35 dB → rounds to -32.4.
        assert!(cell.starts_with("-32.4 dB"), "expected -32.4 dB prefix, got {}", cell);
        assert!(cell.ends_with("decisive against"),
            "expected `decisive against` suffix, got {}", cell);
    }

    #[test]
    fn evidence_cell_indeterminate_carries_no_direction() {
        // Below |5 dB| and outside the noise band, the tier is
        // "indeterminate" — we explicitly refuse to commit to a
        // direction, so adding for/against would dress up noise as
        // a finding.
        let cell = evidence_cell(0.5, 0.1, None);  // ≈ 2.2 dB, band ±0.2
        assert!(cell.contains("indeterminate"), "{cell}");
        assert!(!cell.contains("for"));
        assert!(!cell.contains("against"));
        // Same for negative-but-still-indeterminate.
        let cell = evidence_cell(-0.5, 0.1, None);
        assert!(cell.contains("indeterminate"), "{cell}");
        assert!(!cell.contains("for"));
        assert!(!cell.contains("against"));
    }

    /// The SE gate: the same Δ is a tier against a small SE and `within noise`
    /// against a large one. The dB number is unchanged — only what may be said
    /// about it changes.
    #[test]
    fn evidence_cell_is_gated_by_the_paired_se() {
        assert_eq!(evidence_cell(3.0, 0.5, None), "+13.0 dB, strong for");
        assert_eq!(evidence_cell(3.0, 2.0, None), "+13.0 dB, within noise");
        assert_eq!(evidence_label(3.0, 0.5, None), "strong");
        assert_eq!(evidence_label(3.0, 2.0, None), "within_noise");
        // The boundary is closed on the tier side: |Δ| = 2·se is not "within".
        assert!(!within_noise(3.0, 1.5));
        assert!(within_noise(3.0, 1.500001));
        // An SE that cannot describe a band does not gate.
        assert!(!within_noise(0.0, 0.0));
        assert!(!within_noise(0.1, f64::NAN));
        assert_eq!(evidence_label(0.1, f64::NAN, None), "indeterminate");
    }

    #[test]
    fn evidence_cell_handles_non_finite() {
        // NaN / ±∞ → "—" in the dB column, not a panic.
        assert_eq!(evidence_cell(f64::NAN, 1.0, None), "—");
        assert_eq!(evidence_cell(f64::INFINITY, 1.0, None), "—");
    }

    #[test]
    fn boundary_evidence_from_proposal() {
        // Spot-check the Jeffreys table against the proposal's worked values,
        // each against an SE small enough that the noise gate does not fire.
        // 20 nats × 4.343 ≈ 86.9 dB, "overwhelming" (above 40 dB).
        assert!(evidence_cell(20.0, 1.0, None).contains("overwhelming"));
        // Small gap (0.5 nats ≈ 2.2 dB) should be indeterminate — noise floor.
        assert!(evidence_cell(0.5, 0.1, None).contains("indeterminate"));
        // 3-nat gap (~13 dB) should be "strong" — a few nats of difference
        // on a weekly-obs fit is already beyond anecdotal.
        assert!(evidence_cell(3.0, 0.5, None).contains("strong"));
    }

    #[test]
    fn within_filter_noise_treats_undefined_and_large_mc_se_as_unresolvable() {
        // Undefined MC SE (NaN / +inf from jackknife with < 2 finite replicates)
        // must never fall through to claiming overwhelming model evidence.
        assert!(within_filter_noise(50.0, Some(f64::NAN)));
        assert!(within_filter_noise(50.0, Some(f64::INFINITY)));
        assert_eq!(evidence_label(50.0, 0.1, Some(f64::NAN)), "within_filter_noise");
        assert!(evidence_cell(50.0, 0.1, Some(f64::NAN)).contains("within filter noise"));
        // Very large finite MC SE also keeps the verdict within filter noise.
        assert!(within_filter_noise(20.0, Some(15.0)));
        assert_eq!(evidence_label(20.0, 0.1, Some(15.0)), "within_filter_noise");
        // No replicates (`None`) does not gate.
        assert!(!within_filter_noise(50.0, None));
    }
}
