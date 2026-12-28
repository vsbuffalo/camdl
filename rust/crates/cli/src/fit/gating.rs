//! The convergence check at the one seam where a stored fit is consumed as a
//! warm start — `starts = { from_mle = "@handle" }` or
//! `{ from_posterior = "@handle" }` — and the compound chain-agreement gate
//! an IF2 run is judged by at its end.
//!
//! [`check_source_converged`] refuses a source whose stored verdict is not
//! converged unless `--allow-nonconverged-source` is passed. The check sits
//! where the stored fit is consumed, so it applies to every run that starts
//! from one. Whether a later fit regressed against its source is not checked
//! here; `fit table` shows both.
//!
//! [`check_scout_convergence`] is the compound gate itself — the tail
//! chain-agreement Â on every structural parameter (every one not declared
//! `perturb_only_at_t0`) below `gate.a_thresh`, and the inter-chain clean-eval
//! spread below its decibans floor — which `fit summary` renders for every
//! IF2 run and the source check applies to an IF2 source.

use std::path::Path;

use super::config_v2::GateConfig;
use super::method_result::If2Record;
use super::state::FitState;
use score::convergence::ChainIndex;
use score::evidence::NATS_TO_DB;

/// Soft threshold: a parameter whose Â lies between this and
/// `gate.a_thresh` is warned about but not refused. When `gate.a_thresh ≤
/// A_SOFT` the `SoftWarn` band is empty (every above-soft Â also reaches the
/// hard gate). The renderers colour the bands red (≥ `a_thresh`), yellow
/// (`A_SOFT..a_thresh`) and green (< `A_SOFT`).
pub const A_SOFT: f64 = 1.05;

/// Where one parameter's chain-agreement Â sits relative to **the gate that
/// will actually be applied to it**.
///
/// Derived from `GateConfig::a_thresh`, not from a literal: a band written as
/// a constant disagrees with the gate whenever `a_thresh` differs from it, and
/// the same Â is then marked ✗ in the gate block and ✓ in the parameter table.
///
/// This is the **glyph** band and nothing else. The diagnostic severity ladder
/// — whether a finding is a warning or an error — is a different question with
/// a different answer (`DiagnosticKind::severity`), and merging the two would
/// make "the gate refuses this" and "this is an error-level finding" one knob
/// when they are two.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgreementBand {
    /// Below [`A_SOFT`]: nothing to say.
    Pass,
    /// In `[A_SOFT, a_thresh)`: warned about, not refused. Empty whenever
    /// `a_thresh <= A_SOFT`, which holds for the default `a_thresh`.
    SoftWarn,
    /// At or above `a_thresh` — the comparison
    /// [`check_scout_convergence`] refuses on.
    Fail,
    /// Â is not defined for this parameter: the within-chain variance `W`
    /// collapsed relative to the parameter's scale, so Â would diverge with no
    /// diagnostic meaning and `compute_chain_agreement` returns `NaN`.
    ///
    /// Not a failure. Every comparison against `NaN` is false, so a band
    /// written as an if/else-if chain of `<` falls through to the failure arm
    /// and reports a parameter that was never assessed as one that failed. Nor
    /// a pass: [`If2Assessment::unavailable`] lists these parameters and makes
    /// the compound verdict incomplete, because the decibans leg does not
    /// stand in for a missing Â.
    NotAssessed,
}

impl AgreementBand {
    /// The plain glyph. Colour is the renderer's business — `fit summary`
    /// paints through its own `ok`/`warn`/`err`, the method report through raw
    /// ANSI — so this returns the character alone.
    pub fn glyph(self) -> &'static str {
        match self {
            Self::Pass => "✓",
            Self::SoftWarn => "~",
            Self::Fail => "✗",
            Self::NotAssessed => "n/a",
        }
    }
}

impl GateConfig {
    /// Which band one parameter's Â falls in, under **this** gate.
    ///
    /// Every renderer of the ✓/~/✗ on an Â calls this, and
    /// [`check_scout_convergence`] reduces through the same ladder, so a glyph
    /// agrees with the verdict printed beside it.
    pub fn a_band(&self, a: f64) -> AgreementBand {
        if !a.is_finite() {
            AgreementBand::NotAssessed
        } else if a >= self.a_thresh {
            AgreementBand::Fail
        } else if a >= A_SOFT {
            AgreementBand::SoftWarn
        } else {
            AgreementBand::Pass
        }
    }
}

/// The noise floor of a PF-based log-likelihood estimator at reasonable
/// particle counts, in nats. A between-chain spread past three of these is
/// read as multi-modality in [`format_hard_verdict`].
pub const LOGLIK_EPSILON_MIN: f64 = 3.0;

/// Verdict from the compound convergence check. `SoftWarn` callers
/// should print the named parameters prominently. `Hard`, `DecibansSpread`
/// and `Incomplete` callers should error unless the user passed
/// `--allow-nonconverged-source`, in which case downgrade to a warning.
#[derive(Debug)]
pub enum ScoutGateVerdict {
    Ok,
    SoftWarn { param_agreement: Vec<(String, f64)> },
    Hard {
        /// Every param (initial-state ones included) with Â ≥ `gate.a_thresh`. Named and
        /// sorted worst-first so the error message leads with the
        /// most obvious failure.
        failing: Vec<(String, f64)>,
        /// Every dynamics (non-initial-state) Â, for the full diagnostic table.
        all_structural: Vec<(String, f64)>,
        /// Â for the `perturb_only_at_t0` (initial-state) params, gated like
        /// the rest and listed apart.
        perturb_only_at_t0: Vec<(String, f64)>,
        /// Range of the chains' final logliks (`chain_logliks`), 0 when
        /// fewer than two are recorded. A wide range suggests multi-modality.
        loglik_spread: f64,
    },
    /// Chain agreement Â passed but the inter-chain clean-eval
    /// log-likelihood spread (in decibans) reached
    /// `max(gate.decibans_thresh, 8 · max(SE) · NATS_TO_DB)`: the chains
    /// probably landed in different basins even though their per-parameter
    /// trajectories look stable.
    DecibansSpread {
        delta_db: f64,
        threshold_db: f64,
        sigma_max: f64,
        /// The clean-eval loglik of every chain that reached the eval, with
        /// the chain it belongs to when `fit_state.toml` records it.
        chain_logliks: SpreadChains,
        /// The per-chain comparison the run recorded
        /// (`FitState::chain_loglik_agreement`); `None` for a leaf written
        /// before it was recorded.
        agreement: Option<super::chain_diagnostics::ChainLoglikAgreement>,
    },
    /// No Â failed, but these parameters' Â is not finite (their
    /// within-chain variance collapsed), or the run lost started chains, or
    /// the clean-eval Monte Carlo precision was undefined / too noisy to
    /// resolve `gate.decibans_thresh`. Not a pass.
    Incomplete {
        params: Vec<String>,
        lost_chains: Option<LostChains>,
        mc_precision_insufficient: Option<DecibansLeg>,
        /// True when a multi-chain run lacks >= 2 independent origins (single-origin
        /// fan-out or shared point-start ancestry), so independent multi-start
        /// agreement cannot be certified (D4(a) + Revision #2).
        lacks_independent_origins: bool,
    },
}

/// The per-chain clean-eval logliks behind a `DecibansSpread` refusal.
///
/// The spread itself is computable from the logliks alone, so a missing
/// `chain_eval_ids` must not let a wide spread pass. But a position in
/// `chain_eval_logliks` is not a chain: IF2 drops filter-degenerate chains
/// before the eval, so once any chain is missing, labelling by position names
/// the wrong `chain_N/`. The two cases are therefore distinct values,
/// and only `Named` can name a chain.
#[derive(Debug, Clone, PartialEq)]
pub enum SpreadChains {
    /// `(chain, clean-eval loglik, its standard error)`, the chain carried
    /// from `FitState::chain_eval_ids` and the standard error of the
    /// replicate mean from `FitState::chain_eval_ses`.
    Named(Vec<(ChainIndex, f64, f64)>),
    /// The logliks only: `fit_state.toml` has no `chain_eval_ids`, or a count
    /// that disagrees with the logliks', so no loglik can be attributed.
    Unnamed(Vec<f64>),
}

/// The IF2 convergence assessment of one stored fit: both legs of the
/// compound gate, measured once. Every reader of an IF2 verdict — the
/// warm-start source check ([`check_scout_convergence`]), `fit table`
/// (`method_result::If2Run`) and `fit summary`'s gate block — reads
/// this, so the three cannot disagree about one fit.
///
/// The overall verdict judges every estimated parameter, initial-state
/// (`perturb_only_at_t0`) parameters included: an estimate whose chains
/// disagree is not converged, whatever IF2's perturbation schedule for it.
/// The two kinds are listed apart, so a renderer can also report the
/// dynamics-only sub-verdict ([`If2Assessment::dynamics_a_passes`]).
#[derive(Debug, Clone, PartialEq)]
pub struct If2Assessment {
    /// Finite Â of each dynamics (not `perturb_only_at_t0`) parameter, worst
    /// first.
    pub structural: Vec<(String, f64)>,
    /// Parameters (of either kind) whose Â is not finite — within-chain variance
    /// collapsed, so the statistic is unavailable there. Never a pass: the
    /// decibans leg does not stand in for it, because chains spread along a
    /// ridge can agree in log-likelihood while disagreeing in θ.
    pub unavailable: Vec<String>,
    /// Finite Â of each `perturb_only_at_t0` (initial-state) parameter,
    /// worst first.
    pub perturb_only_at_t0: Vec<(String, f64)>,
    /// The band of the worst finite Â over every parameter (`Pass` when there
    /// is none).
    pub a_band: AgreementBand,
    /// The decibans leg, when the leaf carries clean-eval logliks and SEs for
    /// at least two chains; `None` otherwise (the leg is not run).
    pub spread: Option<DecibansLeg>,
    /// Started chains the run lost (skipped mid-run when their particle
    /// filter degenerated), when there were any. Both legs above were then
    /// measured on the survivors only, so the verdict is incomplete, never a
    /// pass and never "not assessed": a fit that asked for several chains and
    /// finished with one has not shown that they agree.
    pub lost_chains: Option<LostChains>,
    /// True when a multi-chain IF2 fit (`n_chains >= 2`) has `PointShared`
    /// ancestry or fewer than 2 distinct origins among its surviving chains,
    /// so independent multi-start agreement cannot be established.
    pub lacks_independent_origins: bool,
}

/// How many of the chains an IF2 run started reached the end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LostChains {
    pub started: usize,
    pub finished: usize,
}

impl LostChains {
    /// From `fit_state.toml`'s `n_chains` and `n_good_chains`: `Some` only
    /// when fewer finished than started. A leaf that records no
    /// `n_good_chains` (written before IF2 recorded it) reads as none lost.
    pub fn from_state(state: &FitState) -> Option<Self> {
        Self::of(state.n_chains, state.n_good_chains)
    }

    /// From the started and finished chain counts.
    pub fn of(n_chains: usize, n_good_chains: Option<usize>) -> Option<Self> {
        let finished = n_good_chains?;
        (finished < n_chains).then_some(LostChains { started: n_chains, finished })
    }

    pub fn lost(&self) -> usize {
        self.started - self.finished
    }

    /// The sentence every refusal of such a source carries.
    pub fn describe(&self) -> String {
        let consequence = if self.finished == 1 {
            "one chain is left, and there is nothing to compare it with".to_string()
        } else {
            format!("chain agreement was judged on the {} survivors only", self.finished)
        };
        format!(
            "{} of its {} IF2 chains were lost (skipped mid-run when their particle filter \
             degenerated; `chain_starts.tsv` marks them `skipped`), so {consequence}",
            self.lost(), self.started)
    }
}

/// Verdict of the inter-chain clean-eval decibans leg.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecibansVerdict {
    /// Clean-eval precision is sufficient to resolve `decibans_thresh` and the
    /// inter-chain spread is below it.
    Pass,
    /// Inter-chain spread reaches or exceeds the SE-aware threshold: chains
    /// landed in different basins.
    Fail,
    /// Clean-eval Monte Carlo precision is undefined (`NaN`/`inf` SE) or too
    /// noisy (`8 · σ_max · NATS_TO_DB > decibans_thresh`) to resolve a spread
    /// at the configured threshold. Not a pass and not a confirmed basin split.
    Inconclusive,
}

/// The inter-chain clean-eval spread against its SE-aware floor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecibansLeg {
    pub delta_db: f64,
    /// `max(gate.decibans_thresh, 8 · max(SE) · NATS_TO_DB)`, or `NaN` when
    /// any chain's clean-eval SE is undefined.
    pub threshold_db: f64,
    /// Configured decibans threshold before the SE floor.
    pub decibans_thresh: f64,
    pub sigma_max: f64,
    pub verdict: DecibansVerdict,
}

impl DecibansLeg {
    pub fn passes(&self) -> bool {
        self.verdict == DecibansVerdict::Pass
    }

    pub fn fails(&self) -> bool {
        self.verdict == DecibansVerdict::Fail
    }

    pub fn is_inconclusive(&self) -> bool {
        self.verdict == DecibansVerdict::Inconclusive
    }
}

impl If2Assessment {
    /// No finite Â, of any estimated parameter, is in the fail band.
    pub fn a_passes(&self) -> bool {
        self.a_band != AgreementBand::Fail
    }

    /// The dynamics-only sub-verdict: no finite Â of a non-initial-state
    /// parameter fails. Reported beside the overall verdict, never instead
    /// of it.
    pub fn dynamics_a_passes(&self, gate: &GateConfig) -> bool {
        self.structural.iter().all(|(_, a)| gate.a_band(*a) != AgreementBand::Fail)
    }

    /// Every finite Â, worst first: the parameters the verdict judges.
    pub fn all_finite(&self) -> Vec<(String, f64)> {
        let mut all: Vec<(String, f64)> =
            self.structural.iter().chain(&self.perturb_only_at_t0).cloned().collect();
        all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        all
    }

    /// Nothing was assessed: no Â of any kind (the run asked for one chain,
    /// or the leaf predates Â), no decibans leg, and no started chain lost.
    /// Not a pass; a starts-source check still accepts it, having no verdict
    /// to contradict.
    pub fn is_not_assessed(&self) -> bool {
        self.structural.is_empty()
            && self.perturb_only_at_t0.is_empty()
            && self.unavailable.is_empty()
            && self.spread.is_none()
            && self.lost_chains.is_none()
    }

    /// No finite Â failed and the decibans leg did not fail, but some required
    /// Â is unavailable, or the run lost started chains, or clean-eval MC
    /// precision was insufficient to certify the decibans leg: the verdict is
    /// incomplete, which is not a pass.
    pub fn is_incomplete(&self) -> bool {
        self.a_passes()
            && !self.spread.is_some_and(|leg| leg.fails())
            && (!self.unavailable.is_empty()
                || self.lost_chains.is_some()
                || self.lacks_independent_origins
                || self.spread.is_some_and(|leg| leg.is_inconclusive()))
    }

    /// The compound verdict: every started chain finished, every required Â
    /// is available and passes, independent multi-start ancestry is present,
    /// and the decibans leg passes where it was run. A leaf without clean-eval
    /// data is judged on Â alone.
    pub fn passes(&self) -> bool {
        !self.is_not_assessed()
            && self.lost_chains.is_none()
            && !self.lacks_independent_origins
            && self.a_passes()
            && self.unavailable.is_empty()
            && self.spread.is_none_or(|leg| leg.passes())
    }

    /// The worst parameter, of either kind, and its Â.
    pub fn worst(&self) -> Option<(String, f64)> {
        self.all_finite().into_iter().next()
    }
}

/// Measure both legs of the IF2 gate on an IF2 leaf's record under `gate`.
/// The one measurement the warm-start source check, `fit summary` and
/// `fit table` read.
pub fn assess_if2(state: &If2Record, gate: &GateConfig) -> If2Assessment {
    let t0_set: std::collections::HashSet<&str> =
        state.initial_state_params.iter().map(|s| s.as_str()).collect();
    let mut structural: Vec<(String, f64)> = Vec::new();
    let mut unavailable: Vec<String> = Vec::new();
    let mut perturb_only_at_t0: Vec<(String, f64)> = Vec::new();
    for (name, &agreement) in &state.tail_chain_agreement {
        if !agreement.is_finite() {
            unavailable.push(name.clone());
        } else if t0_set.contains(name.as_str()) {
            perturb_only_at_t0.push((name.clone(), agreement));
        } else {
            structural.push((name.clone(), agreement));
        }
    }
    let worst_first = |a: &(String, f64), b: &(String, f64)| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    };
    structural.sort_by(worst_first);
    perturb_only_at_t0.sort_by(worst_first);

    let worst = structural.iter().chain(&perturb_only_at_t0)
        .map(|(_, r)| *r).fold(0.0_f64, f64::max);
    let a_band = gate.a_band(worst);

    let spread = (state.chain_eval_logliks.len() >= 2
        && state.chain_eval_ses.len() == state.chain_eval_logliks.len())
    .then(|| {
        let any_nan_ll = state.chain_eval_logliks.iter().any(|x| x.is_nan());
        let any_bad_se = state.chain_eval_ses.iter().any(|s| !s.is_finite() || *s < 0.0);
        let hi = state.chain_eval_logliks.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lo = state.chain_eval_logliks.iter().cloned().fold(f64::INFINITY, f64::min);
        let delta_db = if any_nan_ll { f64::NAN } else { (hi - lo) * NATS_TO_DB };
        let sigma_max = if any_bad_se {
            f64::NAN
        } else {
            state.chain_eval_ses.iter().cloned().fold(0.0_f64, f64::max)
        };
        let se_floor_db = if sigma_max.is_finite() {
            8.0 * sigma_max * NATS_TO_DB
        } else {
            f64::NAN
        };
        let threshold_db = if se_floor_db.is_finite() {
            gate.decibans_thresh.max(se_floor_db)
        } else {
            f64::NAN
        };
        let verdict = if delta_db.is_infinite() && delta_db.is_sign_positive() {
            // At least one chain scored finite while another collapsed to -inf.
            DecibansVerdict::Fail
        } else if !delta_db.is_finite() || !se_floor_db.is_finite() {
            // Undefined loglik (NaN or all -inf) or undefined SE (NaN/+inf).
            DecibansVerdict::Inconclusive
        } else if delta_db >= threshold_db {
            DecibansVerdict::Fail
        } else if se_floor_db > gate.decibans_thresh {
            // MC noise floor exceeded the configured threshold, so a spread
            // below 8·σ_max cannot prove agreement within `decibans_thresh`.
            DecibansVerdict::Inconclusive
        } else {
            DecibansVerdict::Pass
        };
        DecibansLeg {
            delta_db,
            threshold_db,
            decibans_thresh: gate.decibans_thresh,
            sigma_max,
            verdict,
        }
    });
    let distinct_origins = if !state.chain_origins.is_empty() {
        state
            .chain_origins
            .iter()
            .map(String::as_str)
            .collect::<std::collections::HashSet<_>>()
            .len()
    } else {
        state.n_chains
    };
    let lacks_independent_origins = state.n_chains >= 2
        && (state.effective_ancestry() == super::starts::StartAncestry::PointShared
            || distinct_origins < 2);
    If2Assessment {
        structural,
        unavailable,
        perturb_only_at_t0,
        a_band,
        spread,
        lost_chains: LostChains::of(state.n_chains, state.n_good_chains),
        lacks_independent_origins,
    }
}

/// Check an IF2 leaf's convergence, for the warm-start source check.
///
/// Compound gate, measured by [`assess_if2`]:
///
/// 1. Chain-agreement Â on every estimated param, `perturb_only_at_t0`
///    ones included, must be `< gate.a_thresh`.
///    Failure → `Hard`. Â in `[A_SOFT, gate.a_thresh)` → `SoftWarn`.
/// 2. If both `chain_eval_logliks` and `chain_eval_ses` are populated
///    (≥ 2 entries), the inter-chain decibans-spread of clean-eval
///    log-likelihoods must be below
///    `max(gate.decibans_thresh, 8 · max(SE) · NATS_TO_DB)`. The
///    SE-aware floor prevents penalising chains whose Monte-Carlo
///    spread alone could explain the observed log-lik spread.
///    Failure → `DecibansSpread`, naming chains only when
///    `chain_eval_ids` matches the logliks ([`SpreadChains`]).
///
/// A run that lost started chains is `Incomplete` unless a leg failed
/// outright, Â or not: the survivors are all either leg saw.
///
/// No `tail_chain_agreement` and no lost chain — a run that asked for one
/// chain, or a leaf written before Â was recorded — returns `Ok`: there is
/// no verdict to contradict, and nothing is printed. Missing
/// `chain_eval_*` only skips the decibans leg.
pub fn check_scout_convergence(scout: &FitState, gate: &GateConfig) -> ScoutGateVerdict {
    let lost_chains = LostChains::from_state(scout);
    if scout.tail_chain_agreement.is_empty() {
        return match lost_chains {
            None => ScoutGateVerdict::Ok,
            Some(_) => ScoutGateVerdict::Incomplete {
                params: Vec::new(),
                lost_chains,
                mc_precision_insufficient: None,
                lacks_independent_origins: false,
            },
        };
    }
    let assessed = assess_if2(&If2Record::from_state(scout), gate);

    // Step 1 — Â check. Reduced through `GateConfig::a_band`, which every
    // renderer also calls, so a printed glyph and this verdict
    // cannot disagree about one number.
    match assessed.a_band {
        AgreementBand::Fail => {
            let failing: Vec<(String, f64)> = assessed.all_finite().into_iter()
                .filter(|(_, r)| gate.a_band(*r) == AgreementBand::Fail)
                .collect();
            let loglik_spread = if scout.chain_logliks.len() >= 2 {
                let hi = scout.chain_logliks.iter().cloned()
                    .fold(f64::NEG_INFINITY, f64::max);
                let lo = scout.chain_logliks.iter().cloned()
                    .fold(f64::INFINITY, f64::min);
                hi - lo
            } else { 0.0 };
            return ScoutGateVerdict::Hard {
                failing,
                all_structural: assessed.structural,
                perturb_only_at_t0: assessed.perturb_only_at_t0,
                loglik_spread,
            };
        }
        // The soft band refuses nothing on its own, so the decibans leg and an
        // unavailable Â are checked first; the warning comes last, only for a
        // source that is otherwise accepted. The worst Â is a max over finite
        // entries seeded at 0.0, so `NotAssessed` is unreachable for it.
        AgreementBand::SoftWarn | AgreementBand::Pass | AgreementBand::NotAssessed => {}
    }

    // Step 2 — decibans-spread check on clean-eval logliks. Skipped when the
    // leaf records no clean-eval logliks and standard errors. The ids are not
    // needed to measure the spread, so their absence does not skip the check;
    // it only stops the refusal naming chains.
    if let Some(leg) = assessed.spread {
        if leg.fails() {
            return ScoutGateVerdict::DecibansSpread {
                delta_db: leg.delta_db,
                threshold_db: leg.threshold_db,
                sigma_max: leg.sigma_max,
                // The leg only runs with one standard error per loglik.
                chain_logliks: if scout.chain_eval_ids.len() == scout.chain_eval_logliks.len() {
                    SpreadChains::Named(scout.chain_eval_ids.iter().copied()
                        .zip(scout.chain_eval_logliks.iter().copied())
                        .zip(scout.chain_eval_ses.iter().copied())
                        .map(|((c, ll), se)| (c, ll, se))
                        .collect())
                } else {
                    SpreadChains::Unnamed(scout.chain_eval_logliks.clone())
                },
                agreement: scout.chain_loglik_agreement.clone(),
            };
        }
    }

    if assessed.is_incomplete() {
        return ScoutGateVerdict::Incomplete {
            params: assessed.unavailable,
            lost_chains: assessed.lost_chains,
            mc_precision_insufficient: assessed.spread.filter(|l| l.is_inconclusive()),
            lacks_independent_origins: assessed.lacks_independent_origins,
        };
    }

    // Only a source the assessment passes gets the soft-band warning; every
    // way of not passing has returned above.
    if assessed.a_band == AgreementBand::SoftWarn && assessed.passes() {
        let warnable: Vec<(String, f64)> = assessed.all_finite().into_iter()
            .filter(|(_, r)| gate.a_band(*r) == AgreementBand::SoftWarn)
            .collect();
        return ScoutGateVerdict::SoftWarn { param_agreement: warnable };
    }

    ScoutGateVerdict::Ok
}

/// Render the DecibansSpread verdict as a human error message.
/// Names the spread, the threshold (and which limb of `max(...)` it
/// came from), and the per-chain logliks in nats and decibans — each
/// against its own chain number — so the user can see whether one chain
/// is the obvious outlier and open the right `chain_N/`. With
/// [`SpreadChains::Unnamed`] the logliks are listed without a chain and
/// the message says why.
pub fn format_decibans_spread_verdict(
    delta_db: f64,
    threshold_db: f64,
    sigma_max: f64,
    chain_logliks: &SpreadChains,
    agreement: Option<&super::chain_diagnostics::ChainLoglikAgreement>,
) -> String {
    let se_floor_db = 8.0 * sigma_max * NATS_TO_DB;
    let floor_source = if se_floor_db >= threshold_db {
        format!("8 · σ_max · NATS_TO_DB = 8 · {:.2} · {:.3} ≈ {:.1} dB",
            sigma_max, NATS_TO_DB, se_floor_db)
    } else {
        format!("user-configured floor decibans_thresh = {:.1} dB", threshold_db)
    };
    let mut msg = format!(
        "its chains landed in different basins.\n\n  \
         clean-eval log-likelihood spread:\n    \
         Δℓ = {:.2} dB > threshold = {:.2} dB ({})\n\n  \
         Per-chain clean logliks (nats / dB from worst):\n",
        delta_db, threshold_db, floor_source);
    let chain_logliks = match chain_logliks {
        SpreadChains::Named(v) => v.as_slice(),
        SpreadChains::Unnamed(v) => {
            let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
            let mut sorted = v.clone();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            for ll in &sorted {
                msg.push_str(&format!("    ℓ = {:>9.2}  ({:+.2} dB from worst)\n",
                    ll, (ll - lo) * NATS_TO_DB));
            }
            msg.push_str("\n  fit_state.toml records no `chain_eval_ids` matching these \
                logliks, so they cannot be attributed to chains; re-run that fit to \
                record which chain each belongs to.\n");
            msg.push_str(PICK_ONE);
            return msg;
        }
    };
    let lo = chain_logliks.iter().map(|(_, v, _)| *v).fold(f64::INFINITY, f64::min);
    let mut sorted: Vec<(ChainIndex, f64, f64)> = chain_logliks.to_vec();
    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (chain, ll, se) in &sorted {
        msg.push_str(&format!("    chain {:<2}  ℓ = {:>9.2} ± {:.2}  ({:+.2} dB from worst)\n",
            chain, ll, se, (ll - lo) * NATS_TO_DB));
    }

    // Name the chains driving the spread, so the fix points at a chain index —
    // not just "the spread is wide". The comparison the run recorded
    // (`chain_diagnostics::clean_eval_agreement`): each start's clean loglik
    // against the pooled mean of the others, over the evaluation noise of
    // both (the standard error of the clean-eval replicate mean). IF2 is an
    // optimiser, so a start that differs beyond that noise reached a
    // different optimum. The worst-chain fallback names the low end of a
    // spread no single start explains.
    use super::chain_diagnostics as cd;
    let scores: &[cd::ChainLoglikScore] = agreement.map_or(&[], |a| a.chains.as_slice());
    let flagged = cd::flagged_chains(scores);
    let not_assessed: Vec<String> = scores.iter()
        .filter_map(|s| match &s.outcome {
            cd::ChainLoglikOutcome::NotAssessed(why) => Some(format!("chain {}, {}", s.chain, why.describe())),
            cd::ChainLoglikOutcome::Assessed(_) => None,
        })
        .collect();
    // An optimiser's starts are not symmetric: one above the others reached a
    // better optimum, one below a worse one. Both are named, apart.
    let side = |below: bool| -> Vec<String> {
        flagged.iter()
            .filter(|s| s.test().is_some_and(|t| (t.diff < 0.0) == below))
            .map(|s| format!("chain {}", s.chain))
            .collect()
    };
    if let Some(cutoff) = flagged.first().and_then(|s| s.test()).map(|t| t.cutoff) {
        msg.push('\n');
        for (below, word) in [(false, "above"), (true, "below")] {
            let chains = side(below);
            if !chains.is_empty() {
                msg.push_str(&format!(
                    "  Clean loglik {word} the other chains' beyond its evaluation noise \
                     (Z > {cutoff:.2}): {}\n",
                    chains.join(", ")));
            }
        }
    } else if let Some((worst, _, _)) = chain_logliks.iter()
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    {
        msg.push_str(&format!(
            "\n  Chain driving the spread (lowest clean loglik): chain {worst}\n"));
    }
    for line in &not_assessed {
        msg.push_str(&format!("  Not compared: {line}.\n"));
    }
    if agreement.is_none() {
        msg.push_str("  Not compared chain by chain: fit_state.toml records no \
            chain_loglik_agreement (written before camdl recorded it).\n");
    }

    msg.push_str(PICK_ONE);
    msg
}

/// The remedies closing every `DecibansSpread` message.
const PICK_ONE: &str = "\n  Pick one:\n    \
                  - re-run it with more chains (the wider the spread,\n      \
                    the higher the chance one chain is in the right basin)\n    \
                  - inspect chain_evaluations.tsv to see which candidate\n      \
                    label dominated each chain — divergent labels are a\n      \
                    multimodality signal\n    \
                  - if the spread is genuinely Monte-Carlo noise, raise\n      \
                    [method.loglik_eval] n_particles or n_replicates\n    \
                  - relax the gate via [method.gate].decibans_thresh\n      \
                    or pass --decibans-thresh on the next run\n\n  \
                  To start from it anyway, re-run with --allow-nonconverged-source";

/// Render the Hard verdict as a human error message.
///
/// `gate` is the one this verdict came from, so every glyph in the table is
/// the same comparison the verdict is — not a literal that agrees only while
/// `a_thresh` happens to equal it.
pub fn format_hard_verdict(
    gate: &GateConfig,
    failing: &[(String, f64)],
    all_structural: &[(String, f64)],
    perturb_only_at_t0: &[(String, f64)],
    loglik_spread: f64,
    scout_best_loglik: f64,
    scout_best_chain_values: Option<&[(String, f64)]>,
) -> String {
    let mut msg = format!(
        "it did not converge.\n\n  \
         Tail Â (IF2 chain agreement over the last half of iterations), \
         threshold {:.2}:\n",
        gate.a_thresh);
    for (name, agreement) in all_structural {
        let band = gate.a_band(*agreement);
        let marker = if band == AgreementBand::Pass { " " } else { band.glyph() };
        msg.push_str(&format!("    {} {:<10} Â = {:>6.3}{}\n",
            marker, name, agreement,
            if band == AgreementBand::Fail {
                format!("   (>= {:.2})", gate.a_thresh)
            } else {
                String::new()
            }));
    }
    for (name, agreement) in perturb_only_at_t0 {
        let band = gate.a_band(*agreement);
        let marker = if band == AgreementBand::Pass { " " } else { band.glyph() };
        msg.push_str(&format!(
            "    {} {:<10} Â = {:>6.3}   (initial state, perturb_only_at_t0)\n",
            marker, name, agreement));
    }
    if loglik_spread > 0.0 {
        msg.push_str(&format!("\n  Loglik spread: {:.1} (best chain loglik {:.1})\n",
            loglik_spread, scout_best_loglik));
    }
    if loglik_spread > LOGLIK_EPSILON_MIN * 3.0 {
        msg.push_str("  -> likelihood surface is almost certainly multi-modal.\n");
    }
    msg.push_str(&format!("\n  Failing: {}\n",
        failing.iter().map(|(n, r)| format!("{} (Â={:.2})", n, r))
            .collect::<Vec<_>>().join(", ")));
    msg.push_str("\n  Pick one:\n    \
                  - re-run it with more chains or iterations\n    \
                  - narrow bounds to the basin its best chain found");
    if let Some(vals) = scout_best_chain_values {
        msg.push_str(":\n");
        for (name, value) in vals {
            msg.push_str(&format!("        {} ≈ {:.4}\n", name, value));
        }
        msg.push_str("      copy into [estimate.*] bounds / start values\n    ");
    } else {
        msg.push_str("\n    ");
    }
    msg.push_str("- fix a weakly identified initial-state parameter rather than \
                  estimate it\n\n  \
                  To start from it anyway (the starts may launder multi-modality), re-run \
                  with --allow-nonconverged-source");
    msg
}

/// Refuse a warm-start source whose stored verdict is not converged, unless
/// `allow` (`--allow-nonconverged-source`), in which case say so and proceed.
///
/// An nl-* leaf is judged by the verdict its optimizer recorded
/// (`FitState::optimizer_convergence`). An IF2 leaf carries
/// `tail_chain_agreement`, so it is judged by
/// the compound gate it was run under (`resolved_gate`, else the default). A
/// sampler leaf is judged by its stored R̂ through the same classification
/// `fit summary` renders: `max R̂` at or above the certification threshold,
/// or an unassessable R̂ (a sampler pathology), is not converged; a leaf whose
/// R̂ was never applicable (one chain) is not refused — there is no verdict to
/// contradict. `handle` names the source in the message.
pub fn check_source_converged(leaf: &Path, handle: &str, allow: bool) -> Result<(), String> {
    match source_verdict(leaf, handle)? {
        None => Ok(()),
        Some(msg) if allow => {
            crate::out::detached().say(format_args!(
                "{w} starts source {handle}: {msg}\n  \
                 --allow-nonconverged-source: starting from it anyway.",
                w = crate::out::paint::warning_tag()
            ));
            Ok(())
        }
        Some(msg) => Err(format!("starts source {handle}: {msg}")),
    }
}

/// The stored convergence verdict of the run at `leaf`, by the rule
/// [`check_source_converged`] applies: `None` when converged (or when no
/// verdict applies), `Some` with why not otherwise. A verdict that cannot be
/// read is an error, which no override lifts. `handle` names the run in an
/// error.
pub fn source_verdict(leaf: &Path, handle: &str) -> Result<Option<String>, String> {
    let dir = leaf.to_string_lossy().into_owned();
    use crate::run_meta::FitAlgorithm;
    // A verdict that cannot be read is refused, never read as converged; and
    // `allow` does not lift it — it accepts a verdict of "not converged", not
    // a missing one. Every fit method writes fit_state.toml, and `from_mle`
    // reads its estimate from it.
    let state = FitState::load_input(&dir).map_err(|e| format!(
        "starts source {handle}: cannot read its fit_state.toml, so its convergence \
         cannot be checked: {e}"))?;
    let verdict: Option<String> = match &state {
        // An nl-* leaf's `tail_chain_agreement` holds relative ranges, not
        // IF2's Â; it is judged by the optimizer's own recorded verdict.
        state if matches!(
            super::methods::parse_algorithm(&state.method),
            Some(FitAlgorithm::NlSbplx | FitAlgorithm::NlBobyqa | FitAlgorithm::NlLbfgs)
        ) => nlopt_source_verdict(state),
        // IF2, and a pre-split IF2 leaf (method `scout` / `refine`) that
        // carries Â. A one-chain IF2 leaf has no Â and no verdict to read.
        state if parse_algorithm_is(&state.method, FitAlgorithm::If2)
            || (super::methods::parse_algorithm(&state.method).is_none()
                && !state.tail_chain_agreement.is_empty()) => {
            let gate = state.resolved_gate.clone().unwrap_or_default();
            // A failed leg is refused for itself; when the run also lost
            // chains, the refusal says so, since the failure was measured on
            // the survivors only.
            let lost_note = |msg: String| match LostChains::from_state(state) {
                Some(lost) => format!("{msg}\n\n  Also: {}.", lost.describe()),
                None => msg,
            };
            match check_scout_convergence(state, &gate) {
                ScoutGateVerdict::Ok => None,
                ScoutGateVerdict::SoftWarn { param_agreement } => {
                    // Between the soft and hard bands: usable, but say which
                    // parameters the source's chains only nearly agreed on.
                    let named: Vec<String> = param_agreement
                        .iter()
                        .map(|(n, a)| format!("{n} (Â = {a:.3})"))
                        .collect();
                    crate::out::detached().say(format_args!(
                        "{w} starts source {handle}: chain agreement is \
                         below the certification band on {}",
                        named.join(", "), w = crate::out::paint::warning_tag()
                    ));
                    None
                }
                ScoutGateVerdict::Hard {
                    failing, all_structural, perturb_only_at_t0, loglik_spread,
                } => Some(lost_note(format_hard_verdict(
                    &gate, &failing, &all_structural, &perturb_only_at_t0,
                    loglik_spread, state.best_loglik, None,
                ))),
                ScoutGateVerdict::DecibansSpread {
                    delta_db, threshold_db, sigma_max, chain_logliks, agreement,
                } => Some(lost_note(format_decibans_spread_verdict(
                    delta_db, threshold_db, sigma_max, &chain_logliks, agreement.as_ref(),
                ))),
                ScoutGateVerdict::Incomplete {
                    params,
                    lost_chains,
                    mc_precision_insufficient,
                    lacks_independent_origins,
                } => {
                    let mut why: Vec<String> = Vec::new();
                    if let Some(lost) = lost_chains {
                        why.push(lost.describe());
                    }
                    if lacks_independent_origins {
                        why.push(
                            "its chains descend from a single origin or shared point-start \
                             ancestry, so independent multi-start agreement cannot be \
                             established"
                                .to_string(),
                        );
                    }
                    if !params.is_empty() {
                        why.push(format!(
                            "chain agreement Â is unavailable (not finite; within-chain \
                             variance collapsed) for {}. The decibans leg does not stand in \
                             for it: chains spread along a ridge can agree in log-likelihood \
                             while disagreeing in θ",
                            params.join(", ")));
                    }
                    if let Some(leg) = mc_precision_insufficient {
                        if !leg.sigma_max.is_finite() {
                            why.push(format!(
                                "clean-eval Monte Carlo standard error is undefined (cannot \
                                 verify inter-chain agreement against decibans_thresh = {:.1} dB)",
                                leg.decibans_thresh));
                        } else {
                            why.push(format!(
                                "clean-eval Monte Carlo noise floor 8·σ_max·NATS_TO_DB = {:.1} dB \
                                 (σ_max = {:.2} nats) exceeds decibans_thresh = {:.1} dB \
                                 (observed Δℓ = {:.1} dB), so inter-chain agreement cannot be \
                                 certified",
                                8.0 * leg.sigma_max * NATS_TO_DB,
                                leg.sigma_max,
                                leg.decibans_thresh,
                                leg.delta_db));
                        }
                    }
                    let mut msg = format!(
                        "its convergence verdict is incomplete: {}.", why.join("; and "));
                    if lost_chains.is_some() {
                        msg.push_str(
                            "\n\n  Re-run the source fit so that every chain finishes (more \
                             particles, or narrower bounds that keep the starts where the \
                             filter can follow the data).");
                    }
                    if mc_precision_insufficient.is_some() {
                        msg.push_str(
                            "\n\n  Raise [method.loglik_eval] n_particles or n_replicates so \
                             clean-eval precision can resolve decibans_thresh.");
                    }
                    if lost_chains.is_some()
                        || mc_precision_insufficient.is_some()
                        || lacks_independent_origins
                    {
                        msg.push_str(
                            "\n\n  To start from it anyway, re-run with \
                             --allow-nonconverged-source");
                    }
                    Some(msg)
                }
            }
        }
        state if matches!(
            super::methods::parse_algorithm(&state.method),
            Some(FitAlgorithm::Pgas | FitAlgorithm::Pmmh | FitAlgorithm::Mh)
        ) => sampler_source_verdict(leaf)
            .map_err(|e| format!("starts source {handle}: {e}"))?,
        state => return Err(format!(
            "starts source {handle}: its fit_state.toml names method `{}`, which this \
             camdl cannot judge, so its convergence cannot be checked",
            state.method)),
    };
    Ok(verdict)
}

/// The convergence gate for a `from_posterior` source restricted to a chain
/// subset: the selected chains' own R̂, computed from the source's
/// draws, in place of the whole run's stored verdict. A run diagnosed as
/// multimodal fails its stored verdict by construction; what the next run
/// needs to know is whether the chains it starts from agree.
///
/// Every numeric column of the draws TSV except `chain` and `draw` is judged
/// with the rank-normalized split R̂ `fit summary` reports
/// ([`sim::inference::convergence::rank_convergence`]), against
/// [`score::convergence::RHAT_CONVERGED_THRESHOLD`]. A column constant over
/// the selected rows (a fixed parameter carried in the cloud) has nothing to
/// agree on and is skipped. Anything else that leaves R̂ unassessable — one
/// selected chain, too few draws — is not converged: it cannot be certified.
/// `allow` lifts a not-converged verdict, as for a whole-run source; it does
/// not lift an unreadable file.
pub fn check_subset_converged(
    file: &Path,
    subset: &crate::chain_selection::ChainSelection,
    handle: &str,
    allow: bool,
) -> Result<(), String> {
    let who = format!("starts source {handle} (chains {})", subset.ids_csv());
    match subset_verdict(file, subset, handle)? {
        None => Ok(()),
        Some(msg) if allow => {
            crate::out::detached().say(format_args!(
                "{w} {who}: {msg}\n  --allow-nonconverged-source: starting from them anyway.",
                w = crate::out::paint::warning_tag()
            ));
            Ok(())
        }
        Some(msg) => Err(format!(
            "{who}: {msg}.\n\n  To start from them anyway, re-run with \
             --allow-nonconverged-source"
        )),
    }
}

/// The convergence verdict of the chains `subset` selects from the draws
/// file `file`, by the rule [`check_subset_converged`] applies: `None` when
/// they agree, `Some` with why not otherwise. A file that cannot be read is
/// an error, which no override lifts.
pub fn subset_verdict(
    file: &Path,
    subset: &crate::chain_selection::ChainSelection,
    handle: &str,
) -> Result<Option<String>, String> {
    use score::convergence::RHAT_CONVERGED_THRESHOLD;
    use super::row_convergence::{partition_by_chain, ChainOfDraw};
    use sim::inference::convergence::rank_convergence;
    use score::convergence::ConvergenceError;
    let who = format!("starts source {handle} (chains {})", subset.ids_csv());
    let (header, rows) = super::chain_starts::read_draws_tsv(file)
        .map_err(|e| format!("{who}: {e}"))?;
    let keep = super::chain_starts::select_chain_rows(file, &header, &rows, subset)
        .map_err(|e| format!("{who}: {e}"))?;
    let chain_col = header.iter().position(|h| h == "chain").expect("select_chain_rows checked it");
    let ids = ChainOfDraw(keep.iter().map(|&r| rows[r][chain_col].parse().ok()).collect());
    let mut failing: Vec<String> = Vec::new();
    let mut unassessable: Vec<String> = Vec::new();
    for (c, name) in header.iter().enumerate() {
        if name == "chain" || name == "draw" {
            continue;
        }
        let values: Option<Vec<f64>> = keep.iter()
            .map(|&r| rows[r].get(c).and_then(|v| v.parse::<f64>().ok()))
            .collect();
        let Some(values) = values else { continue }; // a non-numeric column is not a parameter
        let verdict = match partition_by_chain(&values, &ids) {
            None => Err(None),
            Some(grouped) => rank_convergence(&grouped).map_err(Some),
        };
        match verdict {
            Ok(rc) if rc.rhat < RHAT_CONVERGED_THRESHOLD => {}
            Ok(rc) => failing.push(format!("{name} (R̂ = {:.3})", rc.rhat)),
            Err(Some(ConvergenceError::ConstantDraws { .. })) => {}
            Err(_) => unassessable.push(name.clone()),
        }
    }
    let verdict = if !failing.is_empty() {
        Some(format!(
            "the selected chains disagree: {} (threshold {RHAT_CONVERGED_THRESHOLD})",
            failing.join(", ")))
    } else if !unassessable.is_empty() {
        Some(format!(
            "R̂ cannot be computed over the selected chains for {} (one chain, or too few \
             draws per chain), so their agreement is not certified",
            unassessable.join(", ")))
    } else {
        None
    };
    Ok(verdict)
}

fn parse_algorithm_is(method: &str, want: crate::run_meta::FitAlgorithm) -> bool {
    super::methods::parse_algorithm(method) == Some(want)
}

/// An nl-* leaf's verdict: the optimizer's own, recorded at the end of its
/// run. A leaf written before the verdict was recorded cannot be judged, and
/// is refused rather than passed.
fn nlopt_source_verdict(state: &FitState) -> Option<String> {
    match &state.optimizer_convergence {
        Some(v) if v.passes() => None,
        Some(v) => {
            let mut legs = Vec::new();
            if !v.all_chains_converged() {
                legs.push(format!(
                    "{} of its chains ran out of evaluations and {} failed",
                    v.n_maxeval, v.n_failed));
            }
            if v.single_origin_or_point {
                legs.push(
                    "its chains descend from a single origin or shared point start, so \
                     independent multi-start agreement cannot be established"
                        .to_string(),
                );
            }
            if v.chain_agreement_failed {
                legs.push(format!(
                    "its chains ended apart (largest spread {:.1}% of a bound width, {:.3e} \
                     in natural units)", v.max_rel_range * 100.0, v.max_abs_range));
            }
            if v.decibans_failed {
                legs.push(format!(
                    "its converged chains' log-likelihoods differ by {:.1} nats",
                    v.delta_loglik));
            }
            Some(format!("its optimizer did not converge to one optimum: {}.",
                legs.join("; and ")))
        }
        None => Some(
            "it records no optimizer convergence verdict (written before camdl recorded \
             one), so its convergence cannot be checked. Re-run it with `--force`."
                .to_string(),
        ),
    }
}

/// A leaf's stored sampler verdict, through the same classification
/// `fit summary` renders. `Ok(None)` when converged, or when the leaf is not a
/// sampler or its R̂ was never applicable; `Err` when the record or the method
/// result cannot be read — an unreadable verdict is not a converged one.
fn sampler_source_verdict(leaf: &Path) -> Result<Option<String>, String> {
    use super::method_result::MethodResult;
    use score::convergence::{MaxRhat, RHAT_CONVERGED_THRESHOLD};
    let inputs = crate::fit_store::read_run_inputs(leaf)
        .map_err(|e| format!("{e}, so its convergence cannot be checked"))?;
    let method = inputs.get("method").and_then(|m| m.as_str())
        .ok_or("its run_inputs.json names no method, so its convergence cannot be checked")?
        .to_string();
    let typed = MethodResult::load_from(leaf, &method)
        .map_err(|e| format!("cannot load its {method} result, so its convergence cannot be checked: {e}"))?;
    let diag = match &typed {
        MethodResult::Pgas(r) => &r.diagnostics,
        MethodResult::Pmmh(r) => &r.diagnostics,
        _ => return Ok(None),
    };
    Ok(match diag.max_rhat_status() {
        MaxRhat::Reported(v) if v < RHAT_CONVERGED_THRESHOLD => None,
        MaxRhat::Reported(v) => Some(format!(
            "its posterior did not converge: max R̂ = {v:.3}, threshold {RHAT_CONVERGED_THRESHOLD}"
        )),
        MaxRhat::ChainsFrozen { chains } => Some(format!(
            "its posterior did not converge: {}, so its draws include a point mass",
            super::method_result::frozen_chains_clause(&chains)
        )),
        MaxRhat::Unassessable { params } => Some(format!(
            "its R̂ is unavailable for {} — a sampler failure, or a summary that does not \
             record it — so it is not certified",
            params.join(", ")
        )),
        MaxRhat::NotApplicable { .. } | MaxRhat::NoParams => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_leaf(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "camdl_gating_{tag}_{}_{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .unwrap().as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A draws TSV of `n_chains × n_draws` rows with a fixed `mu` column and
    /// a `theta` column whose chain `c` is centred at `centre(c)`, with a
    /// deterministic within-chain wiggle.
    fn draws_tsv(tag: &str, n_chains: usize, n_draws: usize, centre: impl Fn(usize) -> f64) -> std::path::PathBuf {
        let dir = scratch_leaf(tag);
        let mut text = String::from("chain\tdraw\ttheta\tmu\n");
        for c in 0..n_chains {
            for i in 0..n_draws {
                let wiggle = ((i * 7 + c * 3) % 11) as f64 / 11.0 - 0.5;
                text.push_str(&format!("{c}\t{i}\t{}\t0.02\n", centre(c) + wiggle));
            }
        }
        let p = dir.join("draws.tsv");
        std::fs::write(&p, text).unwrap();
        p
    }

    fn keep(ids: Vec<usize>) -> crate::chain_selection::ChainSelection {
        crate::chain_selection::ChainSelection::from_ids(
            ids, crate::chain_selection::Polarity::Keep, "`chains`").unwrap()
    }

    /// gh#1056: the subset gate judges the selected chains by their own R̂.
    /// Chains 0-2 agree and chain 3 sits far away: the whole set fails, the
    /// agreeing subset passes, and the constant `mu` column is skipped.
    #[test]
    fn the_subset_gate_judges_the_selected_chains_alone() {
        let p = draws_tsv("subset_gate", 4, 200, |c| if c == 3 { 50.0 } else { 1.0 });
        let all = keep(vec![0, 1, 2, 3]);
        let err = check_subset_converged(&p, &all, "@src", false).expect_err("chain 3 disagrees");
        assert!(err.contains("theta (R̂ =") && !err.contains("mu"), "{err}");
        assert!(err.contains("--allow-nonconverged-source"), "{err}");
        check_subset_converged(&p, &keep(vec![0, 1, 2]), "@src", false)
            .expect("chains 0-2 agree");
        check_subset_converged(&p, &all, "@src", true).expect("allow lifts a not-converged verdict");
    }

    /// One selected chain has no between-chain comparison: not certified, so
    /// refused unless allowed; an absent chain is refused even when allowed.
    #[test]
    fn the_subset_gate_refuses_what_it_cannot_certify() {
        let p = draws_tsv("subset_gate_one", 3, 100, |_| 1.0);
        let one = keep(vec![1]);
        let err = check_subset_converged(&p, &one, "@src", false).expect_err("one chain");
        assert!(err.contains("not certified") && err.contains("theta"), "{err}");
        check_subset_converged(&p, &one, "@src", true).expect("allow lifts it");
        let absent = keep(vec![0, 9]);
        let err = check_subset_converged(&p, &absent, "@src", true).expect_err("absent chain");
        assert!(err.contains("chain(s) 9"), "{err}");
    }

    /// A source whose verdict cannot be read is refused, not read as
    /// converged — and `--allow-nonconverged-source` does not lift it: the
    /// flag accepts a verdict of "not converged", not a missing one.
    #[test]
    fn a_source_whose_verdict_cannot_be_read_is_refused() {
        // fit_state.toml present but corrupt.
        let corrupt = scratch_leaf("corrupt_state");
        std::fs::write(corrupt.join("fit_state.toml"), "method = \"pgas\"\nseed = [oops\n").unwrap();
        for allow in [false, true] {
            let err = check_source_converged(&corrupt, "@corrupt", allow)
                .expect_err("an unreadable fit_state.toml is refused");
            assert!(err.contains("@corrupt") && err.contains("fit_state.toml"), "{err}");
        }
        std::fs::remove_dir_all(&corrupt).ok();

        // A sampler leaf whose method result cannot be loaded (its
        // run.json names pgas, and its summary is missing).
        let sampler = scratch_leaf("no_summary");
        let mut st = make_state(&[], &[], &[-60.0, -61.0], -60.0);
        st.method = "pgas".into();
        st.save(&crate::fit::output::DirWriter::new(&sampler)).unwrap();
        std::fs::write(sampler.join("run.json"), "{ not json").unwrap();
        let err = check_source_converged(&sampler, "@sampler", false)
            .expect_err("an unreadable run.json is refused");
        assert!(err.contains("@sampler"), "{err}");
        std::fs::remove_dir_all(&sampler).ok();
    }

    /// A source whose `fit_state.toml` predates the schema tag is refused by
    /// the warm-start check, override or not, with the refusal naming the
    /// build that wrote it: its record would otherwise be judged under keys
    /// this build reads differently.
    #[test]
    fn a_source_written_before_the_schema_tag_is_refused() {
        let leaf = scratch_leaf("untagged_state");
        let st = make_state(&[("beta", 1.0)], &[], &[-60.0, -60.1], -60.0);
        st.save(&crate::fit::output::DirWriter::new(&leaf)).unwrap();
        check_source_converged(&leaf, "@old", false).expect("the tagged source is converged");
        let path = leaf.join("fit_state.toml");
        let text = std::fs::read_to_string(&path).unwrap()
            .replace("schema = \"camdl.fit-state/2\"\n", "");
        std::fs::write(&path, text).unwrap();
        for allow in [false, true] {
            let err = check_source_converged(&leaf, "@old", allow)
                .expect_err("an untagged source is refused");
            assert!(err.contains("@old") && err.contains("no schema tag, before camdl.fit-state/2"), "{err}");
        }
        std::fs::remove_dir_all(&leaf).ok();
    }

    /// An nl-* leaf whose starts landed far apart. Its stored
    /// `tail_chain_agreement` holds per-parameter relative ranges (range over
    /// bound width, at most 1 inside the box), not IF2's Â, so judging it
    /// against IF2's default Â threshold (1.01) can never fail it. It must be judged
    /// by the optimizer's own two-leg verdict, which this leaf records as
    /// failed.
    #[test]
    fn an_nlopt_source_whose_starts_disagree_is_refused() {
        let dir = std::env::temp_dir().join(format!(
            "camdl_gating_nl_{}_{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .unwrap().as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("fit_state.toml"), r#"schema = "camdl.fit-state/2"
method = "nl-sbplx"
seed = 1
timestamp = "2026-10-29T00:00:00Z"
best_loglik = -50.0
initial_loglik = nan
best_chain = 0
n_chains = 3
n_good_chains = 3
chain_logliks = [-50.0, -95.0, -140.0]

[start_values]
beta = 0.4

[tail_chain_agreement]
beta = 0.6

[resolved_gate]
a_thresh = 1.01
decibans_thresh = 30.0

[optimizer_convergence]
n_converged = 3
n_maxeval = 0
n_failed = 0
max_rel_range = 0.6
max_abs_range = 2.9
chain_agreement_failed = true
delta_loglik = 90.0
decibans_failed = true
"#).unwrap();
        let got = check_source_converged(&dir, "@nl", false);
        std::fs::remove_dir_all(&dir).ok();
        let err = got.expect_err("an nl-* source whose chains disagree must be refused");
        assert!(err.contains("@nl"), "{err}");
    }

    fn make_state(
        tail_chain_agreement: &[(&str, f64)],
        initial_state_params: &[&str],
        chain_logliks: &[f64],
        best_loglik: f64,
    ) -> FitState {
        FitState {
            method: "scout".into(),
            seed: 1,
            input_hash: None, camdl_version: None,
            best_loglik,
            initial_loglik: f64::NEG_INFINITY,
            best_chain: ChainIndex(1),
            n_chains: chain_logliks.len().max(1),
            n_good_chains: None,
            start_values: Default::default(),
            loglik_type: Some(crate::fit::loglik::LoglikType::If2),
            acceptance_rate: None,
            tail_chain_agreement: tail_chain_agreement.iter()
                .map(|(k, v)| (k.to_string(), *v)).collect(),
            initial_state_params: initial_state_params.iter()
                .map(|s| s.to_string()).collect(),
            chain_logliks: chain_logliks.to_vec(),
            chain_eval_logliks: vec![],
            chain_eval_ids: Vec::new(),
            chain_eval_ses: vec![],
            resolved_gate: None,
            resolved_loglik_eval: None,
            chain_init_source: None,
            chain_starts_kind: None,
            chain_origins: Vec::new(),
            chain_parent_chains: Vec::new(),
            root_fit_id: None,
            starts_ancestry: None,
            from_fit_source_logliks: Vec::new(),
            from_fit_source_ses: Vec::new(),
            dt_check: None,
            pf_noise: None,
            optimizer_convergence: None,
            chain_loglik_agreement: None,
        }
    }

    /// A gate with `a_thresh = 1.10`, above [`A_SOFT`], so the `SoftWarn`
    /// band is non-empty; the default `a_thresh` leaves it empty.
    fn legacy_gate() -> GateConfig {
        GateConfig { a_thresh: 1.10, decibans_thresh: f64::INFINITY }
    }

    #[test]
    fn hard_gate_fires_when_structural_agreement_exceeds_threshold() {
        let s = make_state(
            &[("beta", 3.5), ("gamma", 1.2), ("I0", 16.5)],
            &["I0"],
            &[-60.2, -62.5, -63.3, -64.5, -66.2, -68.7, -854.6],
            -60.2,
        );
        match check_scout_convergence(&s, &legacy_gate()) {
            ScoutGateVerdict::Hard { failing, loglik_spread, .. } => {
                let names: Vec<&str> = failing.iter()
                    .map(|(n, _)| n.as_str()).collect();
                assert!(names.contains(&"beta"),
                    "beta (Â=3.5) must fail the gate: {:?}", names);
                assert!(names.contains(&"gamma"),
                    "gamma (Â=1.2) must fail: {:?}", names);
                // An initial-state (perturb_only_at_t0) param is gated too.
                assert!(names.contains(&"I0"),
                    "I0 (Â=16.5) is perturb_only_at_t0 and still fails: {:?}",
                    names);
                // Loglik spread computed: 854.6 − 60.2 = 794.4
                assert!((loglik_spread - 794.4).abs() < 0.1,
                    "loglik spread {:.1}, expected 794.4", loglik_spread);
            }
            other => panic!("expected Hard, got {:?}", other),
        }
    }

    #[test]
    fn perturb_only_at_t0_agreement_is_gated() {
        // All dynamics params are green; only the perturb_only_at_t0 params
        // have extreme Â. The check fails: an estimate whose chains disagree
        // is not converged, initial state or not.
        let s = make_state(
            &[("beta", 1.02), ("gamma", 1.01), ("I0", 16.5), ("R_init", 5.5)],
            &["I0", "R_init"],
            &[-60.2, -60.5],
            -60.2,
        );
        match check_scout_convergence(&s, &legacy_gate()) {
            ScoutGateVerdict::Hard { failing, .. } => {
                let names: Vec<&str> = failing.iter().map(|(n, _)| n.as_str()).collect();
                assert_eq!(names, vec!["I0", "R_init"], "worst first");
            }
            other => panic!("expected Hard on the initial-state params, got {:?}", other),
        }
        assert!(!assess_if2(&If2Record::from_state(&s), &legacy_gate()).a_passes());
        assert!(assess_if2(&If2Record::from_state(&s), &legacy_gate()).dynamics_a_passes(&legacy_gate()),
            "the dynamics-only sub-verdict passes");
    }

    /// A soft-band Â does not excuse the other legs: a failing decibans leg
    /// or an unavailable Â still refuses, as `fit table` reports `fail_db` /
    /// `incomplete` for the same leaf.
    #[test]
    fn soft_warn_does_not_skip_the_decibans_leg_or_an_unavailable_a() {
        let mut s = make_state(&[("beta", 1.07), ("gamma", 1.02)], &[], &[-60.2, -160.5], -60.2);
        s.chain_eval_logliks = vec![-60.0, -160.0];
        s.chain_eval_ses = vec![0.5, 0.5];
        let gate = GateConfig { a_thresh: 1.10, decibans_thresh: 30.0 };
        assert!(matches!(check_scout_convergence(&s, &gate), ScoutGateVerdict::DecibansSpread { .. }),
            "{:?}", check_scout_convergence(&s, &gate));
        let mut s = make_state(&[("beta", 1.07), ("gamma", f64::NAN)], &[], &[-60.2, -60.5], -60.2);
        s.chain_eval_logliks.clear();
        assert!(matches!(check_scout_convergence(&s, &gate), ScoutGateVerdict::Incomplete { .. }),
            "{:?}", check_scout_convergence(&s, &gate));
    }

    #[test]
    fn soft_warn_between_thresholds() {
        let s = make_state(
            &[("beta", 1.07), ("gamma", 1.02)],
            &[],
            &[-60.2, -60.5],
            -60.2,
        );
        match check_scout_convergence(&s, &legacy_gate()) {
            ScoutGateVerdict::SoftWarn { param_agreement } => {
                let names: Vec<&str> = param_agreement.iter()
                    .map(|(n, _)| n.as_str()).collect();
                assert!(names.contains(&"beta"));
                assert!(!names.contains(&"gamma"),
                    "gamma (1.02) is below soft threshold, shouldn't be warned");
            }
            other => panic!("expected SoftWarn, got {:?}", other),
        }
    }

    #[test]
    fn legacy_state_with_no_agreement_returns_ok() {
        // No tail_chain_agreement (a one-chain run, or a leaf that records no
        // Â): there is no verdict to contradict, so the check returns Ok.
        let s = make_state(&[], &[], &[-60.0], -60.0);
        match check_scout_convergence(&s, &legacy_gate()) {
            ScoutGateVerdict::Ok => (),
            other => panic!("legacy state → Ok, got {:?}", other),
        }
    }

    /// Under the default `a_thresh = 1.01`, a structural Â of 1.05 is a hard
    /// fail, not a soft warning. This is intended.
    #[test]
    fn default_gate_is_strict_about_chain_agreement() {
        let s = make_state(
            &[("beta", 1.05), ("gamma", 1.001)],
            &[],
            &[-60.0, -60.5],
            -60.0,
        );
        match check_scout_convergence(&s, &GateConfig::default()) {
            ScoutGateVerdict::Hard { failing, .. } => {
                let names: Vec<&str> = failing.iter().map(|(n, _)| n.as_str()).collect();
                assert!(names.contains(&"beta"),
                    "default a_thresh = 1.01 must fail beta (Â=1.05): {:?}", names);
            }
            other => panic!("expected Hard under default gate, got {:?}", other),
        }
    }

    /// SE-aware floor, small SE: small SE means
    /// `8·σ_max·NATS_TO_DB` is below the user-configured floor, so the
    /// floor binds. A spread of 100 dB exceeds 30 dB → DecibansSpread.
    #[test]
    fn decibans_spread_fails_when_floor_is_binding() {
        // Spread = 100 dB → 100 / NATS_TO_DB ≈ 23.03 nats.
        let mut s = make_state(
            &[("beta", 1.001)],
            &[],
            &[-60.0, -60.0],   // chain_logliks: not read by the decibans leg
            -60.0,
        );
        s.chain_eval_logliks = vec![-60.0, -60.0 - 100.0 / NATS_TO_DB];
        s.chain_eval_ids = vec![ChainIndex(0), ChainIndex(1)];
        s.chain_eval_ses = vec![0.5, 0.5];   // 8·0.5·NATS_TO_DB ≈ 17.4 dB < 30 dB

        let gate = GateConfig { a_thresh: 1.10, decibans_thresh: 30.0 };
        match check_scout_convergence(&s, &gate) {
            ScoutGateVerdict::DecibansSpread {
                delta_db, threshold_db, sigma_max, chain_logliks, ..
            } => {
                assert!((delta_db - 100.0).abs() < 0.5,
                    "delta_db ≈ 100 dB; got {}", delta_db);
                assert!((threshold_db - 30.0).abs() < 1e-9,
                    "30 dB floor must bind (8·σ·NATS_TO_DB ≈ 17.4 dB < 30); got {}",
                    threshold_db);
                assert!((sigma_max - 0.5).abs() < 1e-12);
                assert!(matches!(&chain_logliks, SpreadChains::Named(v) if v.len() == 2),
                    "ids recorded, so the chains are named: {chain_logliks:?}");
            }
            other => panic!("expected DecibansSpread, got {:?}", other),
        }
    }

    /// Large SE pushing `8·σ_max·NATS_TO_DB` above `decibans_thresh` (here
    /// 173.7 dB > 30 dB) must yield `Incomplete` (insufficient MC precision),
    /// NOT automatic agreement (`Ok`), even when the observed spread (100 dB)
    /// is below the inflated 8·σ_max floor.
    #[test]
    fn decibans_spread_is_incomplete_when_se_floor_drowns_out_threshold() {
        let mut s = make_state(
            &[("beta", 1.001)],
            &[],
            &[-60.0, -60.0],
            -60.0,
        );
        s.chain_eval_logliks = vec![-60.0, -60.0 - 100.0 / NATS_TO_DB];
        s.chain_eval_ids = vec![ChainIndex(0), ChainIndex(1)];
        s.chain_eval_ses = vec![5.0, 5.0];   // 8·5·NATS_TO_DB ≈ 173.7 dB > 30 dB

        let gate = GateConfig { a_thresh: 1.10, decibans_thresh: 30.0 };
        match check_scout_convergence(&s, &gate) {
            ScoutGateVerdict::Incomplete { mc_precision_insufficient: Some(leg), .. } => {
                assert!(leg.is_inconclusive());
                assert!((leg.sigma_max - 5.0).abs() < 1e-12);
            }
            other => panic!("expected Incomplete(mc_precision_insufficient), got {:?}", other),
        }

        // Undefined SE (NaN or +inf from jackknife with <2 finite replicates)
        // must also yield Incomplete, never Ok.
        for bad_se in [f64::NAN, f64::INFINITY] {
            let mut u = make_state(&[("beta", 1.001)], &[], &[-60.0, -60.0], -60.0);
            u.chain_eval_logliks = vec![-60.0, -60.1];
            u.chain_eval_ids = vec![ChainIndex(0), ChainIndex(1)];
            u.chain_eval_ses = vec![0.2, bad_se];
            assert!(
                matches!(
                    check_scout_convergence(&u, &gate),
                    ScoutGateVerdict::Incomplete { mc_precision_insufficient: Some(_), .. }
                ),
                "bad_se={bad_se} must be Incomplete, not Ok"
            );
        }

        // If the observed spread STILL exceeds the inflated 8·σ_max floor
        // (here 250 dB > 173.7 dB), it is a confirmed DecibansSpread failure.
        let mut huge = make_state(&[("beta", 1.001)], &[], &[-60.0, -60.0], -60.0);
        huge.chain_eval_logliks = vec![-60.0, -60.0 - 250.0 / NATS_TO_DB];
        huge.chain_eval_ids = vec![ChainIndex(0), ChainIndex(1)];
        huge.chain_eval_ses = vec![5.0, 5.0];
        assert!(matches!(check_scout_convergence(&huge, &gate), ScoutGateVerdict::DecibansSpread { .. }));
    }

    /// When the clean-eval fields are absent the decibans check is skipped
    /// silently. The Â check still runs.
    #[test]
    fn missing_clean_eval_fields_skip_decibans_check() {
        let s = make_state(
            &[("beta", 1.001)],
            &[],
            &[-60.0, -200.0],   // wide chain_logliks spread, which the decibans leg does not read
            -60.0,
        );
        match check_scout_convergence(&s, &GateConfig::default()) {
            ScoutGateVerdict::Ok => (),
            other => panic!("missing clean_eval fields → Ok; got {:?}", other),
        }
    }

    /// `(chain, loglik, se)` triples for contiguous chains counted from 0,
    /// every clean-eval loglik known to standard error 0.5.
    fn indexed(logliks: &[f64]) -> SpreadChains {
        indexed_se(logliks, 0.5)
    }

    fn indexed_se(logliks: &[f64], se: f64) -> SpreadChains {
        SpreadChains::Named(logliks.iter().enumerate().map(|(i, &v)| (ChainIndex(i), v, se)).collect())
    }

    /// The comparison an IF2 run records for these clean evaluations.
    fn recorded(chains: &SpreadChains) -> Option<super::super::chain_diagnostics::ChainLoglikAgreement> {
        let SpreadChains::Named(v) = chains else { return None };
        let ids: Vec<ChainIndex> = v.iter().map(|t| t.0).collect();
        let ll: Vec<f64> = v.iter().map(|t| t.1).collect();
        let se: Vec<f64> = v.iter().map(|t| t.2).collect();
        super::super::chain_diagnostics::clean_eval_agreement(&ids, &ll, &se)
    }

    /// [`format_decibans_spread_verdict`] with the comparison the run records.
    fn spread_msg(delta_db: f64, threshold_db: f64, sigma_max: f64, chains: &SpreadChains) -> String {
        format_decibans_spread_verdict(delta_db, threshold_db, sigma_max, chains, recorded(chains).as_ref())
    }

    /// The refusals a user reads do not say "scout": a fit has no stage of
    /// that name, so "re-run the scout" sends the reader looking for one.
    #[test]
    fn the_refusals_name_no_retired_stage() {
        let named = spread_msg(240.0, 30.0, 0.5, &indexed(&[-60.0, -61.0, -300.0]));
        let unnamed = spread_msg(240.0, 30.0, 0.5, &SpreadChains::Unnamed(vec![-60.0, -300.0]));
        let gate = GateConfig { a_thresh: 1.10, decibans_thresh: 30.0 };
        let hard = format_hard_verdict(
            &gate, &[("beta".into(), 1.4)], &[("beta".into(), 1.4)], &[], 50.0, -60.0,
            Some(&[("beta".into(), 0.5)]));
        for msg in [named, unnamed, hard] {
            assert!(!msg.to_lowercase().contains("scout"), "{msg}");
        }
    }

    /// gh#406: the DecibansSpread message names the chain that differs, not
    /// just the aggregate spread. A start 240 nats below five that agree
    /// within their evaluation noise is named.
    #[test]
    fn decibans_message_names_a_clear_outlier_chain() {
        // Five chains near -60, chain 5 stuck at -300; six chains → z* = 3.76.
        let chain_logliks = indexed(&[-60.0, -60.4, -59.6, -60.5, -60.2, -300.0]);
        let msg = spread_msg(240.0, 30.0, 0.5, &chain_logliks);
        assert!(
            msg.contains("Clean loglik below the other chains' beyond its evaluation noise \
                          (Z > 3.76): chain 5\n"),
            "message must name chain 5, and only it:\n{msg}"
        );
        assert!(!msg.contains("Clean loglik above"), "{msg}");
        assert!(msg.contains("chain 5   ℓ =   -300.00 ± 0.50"), "the noise is printed:\n{msg}");
    }

    /// gh#406: two co-stuck chains among six are both named, and the four
    /// that agree are not.
    #[test]
    fn decibans_message_names_both_co_stuck_chains() {
        // Four good (jittered) near -60, two stuck near -400 (chains 4 and 5).
        let chain_logliks = indexed(&[-60.0, -60.4, -59.6, -60.5, -400.0, -401.0]);
        let msg = spread_msg(340.0, 30.0, 0.5, &chain_logliks);
        let outliers = msg.lines().find(|l| l.contains("beyond its evaluation noise"))
            .unwrap_or_else(|| panic!("both co-stuck chains must be flagged:\n{msg}"));
        assert!(!outliers.contains("chain 0") && !outliers.contains("chain 3"), "{msg}");
        assert!(outliers.contains("chain 4"), "must name chain 4:\n{msg}");
        assert!(outliers.contains("chain 5"), "must name chain 5:\n{msg}");
        assert!(
            !msg.contains("Chain driving the spread"),
            "the fallback must NOT fire when robust outliers are found:\n{msg}"
        );
    }

    /// gh#406: the fallback. A spread that no single start explains beyond
    /// its evaluation noise (here each clean loglik is uncertain to 15 nats)
    /// still triggers the gate, so the message names the single worst chain
    /// driving the low end — always actionable.
    #[test]
    fn decibans_message_fallback_names_worst_on_smooth_spread() {
        let chain_logliks = indexed_se(&[-60.0, -70.0, -80.0, -90.0, -100.0, -110.0], 15.0);
        let scores = recorded(&chain_logliks).expect("named chains are compared").chains;
        assert!(
            scores.iter().all(|s| s.test().is_some_and(|t| !t.flagged)),
            "precondition: no start differs beyond its noise: {scores:?}"
        );
        let msg = spread_msg(150.0, 30.0, 15.0, &chain_logliks);
        assert!(
            msg.contains("Chain driving the spread (lowest clean loglik): chain 5"),
            "fallback must name the worst chain (-110 → chain 5):\n{msg}"
        );
        assert!(!msg.contains("beyond its evaluation noise"), "no flagged-chain line on a smooth spread:\n{msg}");
    }

    /// gh#978: the refusal names chains by their id, not by their position in
    /// `chain_eval_logliks`. IF2 drops PF-degenerate chains before the
    /// loglik-eval, so once any chain is missing a position is not a chain,
    /// and the user who opens the named `chain_N/` reads the wrong one.
    #[test]
    fn decibans_refusal_names_the_low_chain_by_its_id_not_its_position() {
        let mut s = make_state(&[("beta", 1.001)], &[], &[-60.0, -60.0], -60.0);
        // Chain 1 died in the filter; the chains that reached the eval are 0 and 2.
        s.chain_eval_ids = vec![ChainIndex(0), ChainIndex(2)];
        s.chain_eval_logliks = vec![-60.0, -300.0];
        s.chain_eval_ses = vec![0.5, 0.5];
        // As the run records it, from the same three fields.
        s.chain_loglik_agreement = super::super::chain_diagnostics::clean_eval_agreement(
            &s.chain_eval_ids, &s.chain_eval_logliks, &s.chain_eval_ses);
        let gate = GateConfig { a_thresh: 1.10, decibans_thresh: 30.0 };
        let msg = match check_scout_convergence(&s, &gate) {
            ScoutGateVerdict::DecibansSpread {
                delta_db, threshold_db, sigma_max, chain_logliks, agreement,
            } => format_decibans_spread_verdict(
                delta_db, threshold_db, sigma_max, &chain_logliks, agreement.as_ref()),
            other => panic!("expected DecibansSpread, got {other:?}"),
        };
        assert!(
            msg.contains("Clean loglik below the other chains' beyond its evaluation noise \
                          (Z > 3.48): chain 2\n"),
            "the low chain is chain 2 (its directory is chain_2/), not row 1:\n{msg}"
        );
        assert!(msg.contains("Clean loglik above the other chains' beyond its evaluation noise \
                              (Z > 3.48): chain 0\n"), "{msg}");
        assert!(
            !msg.contains("chain 1"),
            "chain 1 never reached the eval and must not be named:\n{msg}"
        );
    }

    /// Without the ids the spread is still measurable, so a wide one is still
    /// refused — a missing field must not certify convergence. The refusal
    /// lists the logliks without naming a chain, since a position in
    /// `chain_eval_logliks` is not a chain (gh#978).
    #[test]
    fn decibans_leg_refuses_without_the_chain_ids_and_names_no_chain() {
        let mut s = make_state(&[("beta", 1.001)], &[], &[-60.0, -60.0], -60.0);
        s.chain_eval_logliks = vec![-60.0, -300.0];
        s.chain_eval_ses = vec![0.5, 0.5];
        let gate = GateConfig { a_thresh: 1.10, decibans_thresh: 30.0 };
        let msg = match check_scout_convergence(&s, &gate) {
            ScoutGateVerdict::DecibansSpread {
                delta_db, threshold_db, sigma_max, chain_logliks, agreement,
            } => {
                assert_eq!(chain_logliks, SpreadChains::Unnamed(vec![-60.0, -300.0]));
                assert_eq!(agreement, None, "no ids, nothing attributed");
                format_decibans_spread_verdict(
                    delta_db, threshold_db, sigma_max, &chain_logliks, agreement.as_ref())
            }
            other => panic!("expected DecibansSpread without ids, got {other:?}"),
        };
        assert!(!msg.contains("chain 0") && !msg.contains("chain 1"),
            "no chain may be named without the ids:\n{msg}");
        assert!(msg.contains("cannot be attributed to chains"), "{msg}");
        assert!(msg.contains("-300.00"), "the logliks are still listed:\n{msg}");
    }
}
