//! Typed inference diagnostics — machine-readable, severity-classified,
//! serializable to JSON for other programs, such as CI pipelines, to read.
//!
//! Call sites push `DiagnosticKind` variants; the collector handles
//! rendering, severity, hints, and serialization.

use serde::{Serialize, Deserialize};

use score::num::json_f64;

/// Severity level for inference diagnostics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

/// A typed diagnostic emitted during inference.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Diagnostic {
    pub kind: DiagnosticKind,
    pub severity: Severity,
    pub message: String,
    /// The inference method that emitted it (`if2`, `pgas`, `pmmh`, `nuts`,
    /// …): the label of the `method` store level the run wrote under, which
    /// is what every collector is constructed with.
    pub method: String,
    // No time: `diagnostics.json` is part of a fit leaf's stored bytes, which
    // are a function of the computation, and a finding's wall-clock time is a
    // property of the execution. The event log records when each finding was
    // pushed (its `elapsed`), and the execution record when the run started.
}

/// The θ-move kernel behind an acceptance rate. Bands differ: random-walk MH
/// is healthy in about [15%, 50%]; NUTS dual averaging targets 0.8, healthy
/// in about [60%, 95%]. Applying the random-walk band to NUTS would report
/// every well-tuned NUTS fit as `severity: error`, burying real failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceptanceKernel {
    RandomWalk,
    Nuts,
}

impl AcceptanceKernel {
    /// The healthy acceptance band `(lo, hi)`, inclusive at both ends.
    ///
    /// These numbers are defined only here: the emitter
    /// ([`acceptance_diagnostic`]) decides with them and the message renders
    /// them, so the band a user reads is the band that was applied.
    ///
    /// Random-walk MH: optimal scaling for a high-dimensional target is 0.234
    /// (Roberts, Gelman & Gilks 1997, _Ann. Appl. Probab._ 7(1):110-120), and
    /// `[0.15, 0.50]` is the band around it that camdl uses. NUTS: dual
    /// averaging targets 0.8 by construction, so a rate of 0.9-0.99 is the
    /// sampler working, not failing.
    pub fn healthy_band(self) -> (f64, f64) {
        match self {
            Self::RandomWalk => (0.15, 0.50),
            Self::Nuts => (0.60, 0.95),
        }
    }

    /// The band outside which an unhealthy rate is an **error** rather than a
    /// warning, `(lo, hi)`: random-walk MH below 5% or above 80% is a chain
    /// that is not moving or not exploring; a NUTS block below 30% or above
    /// 99% is a step size that has collapsed or blown up. The severity
    /// ladder, distinct from [`healthy_band`](Self::healthy_band), which
    /// decides whether there is a finding at all.
    pub fn error_band(self) -> (f64, f64) {
        match self {
            Self::RandomWalk => (0.05, 0.80),
            Self::Nuts => (0.30, 0.99),
        }
    }

    /// The healthy band as a record a reader keys on: what a run publishes
    /// for its acceptance diagnostics before any finding fires (the event
    /// log's `begin` line), and what an `acceptance_rate_unhealthy` finding
    /// carries.
    pub fn band(self) -> AcceptanceBand {
        let (band_lo, band_hi) = self.healthy_band();
        AcceptanceBand { kernel: self, band_lo, band_hi }
    }
}

/// The θ-move of a [`DiagnosticKind::ChainFrozen`] chain, and what it
/// recorded after burn-in.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kernel", rename_all = "snake_case")]
pub enum FrozenSampler {
    /// PGAS's NUTS block. Under NUTS a sweep "accepts" when the trajectory
    /// ends at a point other than the one it started from; a divergent
    /// trajectory never does.
    Nuts {
        /// The step size adaptation ended on, which every post-burn-in step
        /// used. `None` when no post-burn-in sweep of this run recorded one.
        #[serde(with = "json_f64::option")]
        step_size: Option<f64>,
        /// Post-burn-in steps that diverged.
        n_divergent: usize,
    },
    /// Random-walk Metropolis-Hastings (PMMH, `mh`, PGAS without gradients):
    /// no proposal was accepted.
    RandomWalk,
}

/// An acceptance kernel's healthy band, as fractions in `[0, 1]`, inclusive
/// at both ends ([`AcceptanceKernel::healthy_band`]).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AcceptanceBand {
    pub kernel: AcceptanceKernel,
    #[serde(with = "json_f64")]
    pub band_lo: f64,
    #[serde(with = "json_f64")]
    pub band_hi: f64,
}

/// [`band_label`] of a finding's recorded band, or `(band not recorded)`
/// when the entry does not carry one: no number is guessed.
fn recorded_band_label(kernel: AcceptanceKernel, lo: Option<f64>, hi: Option<f64>) -> String {
    match (lo, hi) {
        (Some(lo), Some(hi)) => band_label(kernel, lo, hi),
        _ => "(band not recorded)".to_string(),
    }
}

/// A healthy band as it appears in a message, naming the kernel it belongs
/// to: `[15%, 50%] (random-walk MH)`.
fn band_label(kernel: AcceptanceKernel, lo: f64, hi: f64) -> String {
    let who = match kernel {
        AcceptanceKernel::RandomWalk => "random-walk MH",
        AcceptanceKernel::Nuts => "NUTS block; ~80% is the target",
    };
    format!("[{:.0}%, {:.0}%] ({})", lo * 100.0, hi * 100.0, who)
}

/// The diagnostic an acceptance `rate` deserves under `kernel`, or `None` when
/// it is inside that kernel's healthy band. `chain` is the chain whose rate it
/// is, when the rate belongs to one.
///
/// Every emitter routes through this rather than re-deriving the comparison,
/// so the band that decides whether a finding fires is the band its message
/// names; a band decided in one place and rendered from another can drift
/// apart from it.
pub fn acceptance_diagnostic(
    chain: Option<usize>,
    rate: f64,
    param: Option<String>,
    kernel: AcceptanceKernel,
) -> Option<DiagnosticKind> {
    let (lo, hi) = kernel.healthy_band();
    (!(lo..=hi).contains(&rate)).then_some(DiagnosticKind::AcceptanceRateUnhealthy {
        rate, param, kernel, chain_id: chain, band_lo: Some(lo), band_hi: Some(hi),
    })
}

/// An acceptance rate as every per-chain surface prints it: one decimal at 1%
/// and above, two significant digits below (`39.6%`, `0.10%`, `0.050%`), so a
/// chain's rate never reads at two precisions in one block. `0.0%` for a chain
/// that accepted nothing.
pub fn fmt_rate(rate: f64) -> String {
    let pct = rate * 100.0;
    if !pct.is_finite() {
        return format!("{pct}%");
    }
    if pct == 0.0 || pct.abs() >= 1.0 {
        return format!("{pct:.1}%");
    }
    // Two significant digits: the leading digit sits at 10^floor(log10 pct),
    // so one more decimal than that exponent's magnitude.
    let decimals = (1 - pct.abs().log10().floor() as i32).max(0) as usize;
    format!("{pct:.decimals$}%")
}

/// Machine-readable diagnostic classification.
///
/// Each variant carries exactly the data needed for programmatic decisions.
/// The variant name is the stable identifier that downstream tooling and
/// CI pipelines should match on.
///
/// Every `f64` a variant carries, nested ones included, is written through
/// [`json_f64`]: a finite value is the plain JSON number, a non-finite one is
/// `"inf"` / `"-inf"` / `"NaN"`. Without it `serde_json` writes `null`, which
/// does not read back as an `f64`, so one infinite R̂ would make the whole
/// `diagnostics.json` unreadable, refused chains' records with it. A new `f64`
/// field takes the same attribute; `every_variant_round_trips_non_finite_
/// numbers_losslessly` fails on one that does not.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DiagnosticKind {
    // ── Convergence ──────────────────────────────────────────────
    RhatHigh {
        param: String,
        #[serde(with = "json_f64")]
        rhat: f64,
        #[serde(with = "json_f64")]
        threshold: f64,
    },
    MultimodalLikelihood {
        #[serde(with = "json_f64")]
        ll_spread: f64,
        #[serde(with = "json_f64")]
        max_chain_agreement: f64,
    },
    ConvergenceIncomplete {
        #[serde(with = "json_f64")]
        max_chain_agreement: f64,
        n_unconverged: usize,
        n_total: usize,
    },

    // ── ESS / Particle Filter ────────────────────────────────────
    LowESS {
        #[serde(with = "json_f64")]
        obs_time: f64,
        #[serde(with = "json_f64")]
        ess: f64,
        n_particles: usize,
        #[serde(with = "json_f64")]
        ess_fraction: f64,
    },
    LowESSAtMLE {
        #[serde(with = "json_f64")]
        ess_mean: f64,
        #[serde(with = "json_f64")]
        ess_min: f64,
        n_particles: usize,
    },
    InitialLoglikInfinite,
    /// IF2's final estimate scored −∞ in every chain although a chain's
    /// start scores finite: the check runs on the perturbed swarm's
    /// estimate, not on the start, so the perturbation moved the swarm
    /// where the data rule it out. `steps` are `name=step` for each
    /// parameter, the step in its transformed coordinate.
    PerturbedSwarmInfeasible {
        #[serde(with = "json_f64")]
        start_loglik: f64,
        steps: Vec<String>,
    },
    /// The chain's *initial* likelihood evaluation at its starting θ failed
    /// (typically a `PFDegenerate` from the filter, or a PGAS start with zero
    /// posterior density). The chain is skipped; other chains in a
    /// multi-chain run continue normally. The reason string carries the
    /// upstream diagnostic (e.g. "ESS collapsed at obs 7 after 0.4s") so the
    /// user can tell which init was pathological.
    BadInit {
        /// The chain's number, counted from 0 like every chain index camdl
        /// shows: the same number as the `chain_N/` directory, the
        /// stderr refusal, `chain_starts.tsv`'s `chain_id` column,
        /// `progress.json`'s per-chain rows and `draws.tsv`'s `chain` column,
        /// so this record joins the others with no arithmetic.
        chain_id: usize,
        /// Estimated parameter name → starting value on the natural
        /// scale, exactly as offered to the inference engine.
        #[serde(with = "json_f64::map")]
        params: std::collections::BTreeMap<String, f64>,
        /// One-line cause from the upstream PFDegenerateKind /
        /// fallback message. Surface in the diagnostic so the user
        /// can correlate with chain_starts.tsv.
        reason: String,
        /// What the swarm managed at the observation that lost support,
        /// one record per declared stream, keyed by stream name and
        /// observation time. The structured half of `reason`, which is
        /// rendered from these same fields — so a consumer reads them
        /// instead of regexing the prose. Empty for a chain whose start
        /// failed some other way (a PF degeneracy, an all-dead swarm):
        /// no observation was scored, so there is nothing to report.
        attempts: Vec<crate::inference::obs_attempt::StreamAttempt>,
    },

    /// One IF2 chain encountered observation windows where every live particle
    /// scored `−∞` (`ESS = 0`, filtering failure). IF2 continued through those
    /// windows without resampling (matching `pomp::mif2`) and omitted them
    /// from the perturbed log-likelihood trace; the chain's final estimate is
    /// still scored independently by `loglik_eval`.
    If2FilteringFailure {
        chain_id: usize,
        n_failures: usize,
        n_low_ess: usize,
        n_iters_affected: usize,
        n_iters_total: usize,
        #[serde(with = "json_f64")]
        min_ess: f64,
    },

    // ── NUTS ─────────────────────────────────────────────────────
    MaxTreeDepthHits {
        n_hits: usize,
        n_sweeps: usize,
        #[serde(with = "json_f64")]
        pct: f64,
        max_depth: usize,
    },
    DivergentTransitions {
        n_divergent: usize,
        n_sweeps: usize,
    },

    // ── Any sampler ──────────────────────────────────────────────
    /// Every retained draw of one chain is the same parameter vector:
    /// the chain took no step after burn-in, so its draws are a point mass at
    /// wherever it stood when warm-up ended, not a sample from the posterior.
    ///
    /// Distinct from [`Self::AcceptanceRateUnhealthy`], which is a rate
    /// against a band. A PGAS rate counts the warm-up sweeps, so a chain that
    /// moved on 7 of 10 warm-up sweeps and never after reads 12%, which looks
    /// like a poorly tuned chain rather than a stopped one; and for a frozen
    /// chain the rate adds nothing the frozen finding does not say. A frozen
    /// chain's acceptance finding is therefore not raised (the runners skip
    /// it), and under NUTS neither is its [`Self::DivergentTransitions`]: the
    /// divergence count is carried here.
    ChainFrozen {
        /// The chain's number, as its `chain_N/` directory carries it.
        chain_id: usize,
        /// The chain's retained draws, all one parameter vector.
        n_draws: usize,
        /// The warm-up length, `burn_in` as configured: sweeps for PGAS,
        /// iterations for PMMH and `mh`.
        burn_in: usize,
        /// Post-burn-in steps the chain took in which θ could have moved.
        n_steps: usize,
        /// The θ-move that did not move, with what it recorded.
        sampler: FrozenSampler,
    },
    /// One chain's mean log-likelihood differs from the pooled mean of the
    /// other chains by more than the standard error of the difference
    /// explains: the leave-one-out `Z` of `cli::fit::chain_diagnostics`, above
    /// its Bonferroni cutoff. It corroborates R̂ and ESS; it is not the
    /// convergence verdict, and it does not name a cause: a side mode, a ridge along a weakly identified
    /// parameter, a chain that has not mixed, or for IF2 a start that reached
    /// another optimum all produce it.
    ChainLoglikDiffers {
        chain_id: usize,
        /// What was compared: the trace column whose retained mean it is
        /// (`log_likelihood`, or `obs_ll` for PGAS), or `clean_loglik` for
        /// IF2's clean-evaluation means.
        column: String,
        /// The chain's mean minus the other chains' pooled mean, in nats.
        #[serde(with = "json_f64")]
        diff: f64,
        /// `|diff|` over its standard error.
        #[serde(with = "json_f64")]
        z: f64,
        /// The cutoff `z` exceeded.
        #[serde(with = "json_f64")]
        cutoff: f64,
    },

    // ── PGAS ─────────────────────────────────────────────────────
    DegenerateAncestorSampling {
        #[serde(with = "json_f64")]
        pct: f64,
        n_degenerate: usize,
        n_substeps: usize,
    },
    LowTrajectoryRenewal {
        #[serde(with = "json_f64")]
        renewal: f64,
    },
    /// Renewal is concentrated at the end of the series: the per-bin profile
    /// rises steeply from the first bin to the last.
    ///
    /// A **different** finding from [`Self::LowTrajectoryRenewal`], which keys
    /// on the aggregate. The aggregate is a weighted mean over the bins, and
    /// its late terms are high in most runs, so a run whose early bins sit
    /// near zero can still average a third and never trip the aggregate rule.
    /// Keyed on the shape (`last_bin − first_bin`) rather than the level, so a
    /// run that renews poorly but uniformly in time draws the aggregate
    /// finding instead: that is a different failure with a different remedy.
    ///
    /// # What this finding does not claim
    ///
    /// **It does not name a cause.** The gradient reads only the two end bins,
    /// so it cannot distinguish the two shapes that produce a steep rise, and
    /// [`Self::render`] therefore describes the shape and hands the reader the
    /// discriminator rather than asserting a mechanism:
    ///
    /// - a **flat, near-zero early region followed by a step**: the coalesced
    ///   genealogy;
    /// - a **smooth monotone ramp**: the ordinary finite coalescence depth of
    ///   a long series, which fires with a respectable prefix (a ramp with no
    ///   flat region can fire with an early-half mean near one half). Firing
    ///   is defensible on both; a prefix near one half is not a path "held at
    ///   the reference", and a message saying so would contradict the number
    ///   printed beside it.
    PathRenewalCoalesced {
        /// Mean renewal over the first half of the bins.
        #[serde(with = "json_f64")]
        prefix: f64,
        /// `last_bin − first_bin`. Near 0 when renewal is uniform in time,
        /// large when it is concentrated late. Reads only the two end bins;
        /// see the type doc for what it therefore cannot say.
        #[serde(with = "json_f64")]
        gradient: f64,
        /// Renewal in the first bin: the earliest tenth of the series, where
        /// the initial condition and the earliest dynamics live.
        #[serde(with = "json_f64")]
        first_bin: f64,
        /// Renewal in the last bin.
        #[serde(with = "json_f64")]
        last_bin: f64,
        /// The aggregate `trajectory_renewal` this profile resolves, so the
        /// message can say what reading the aggregate alone would have given.
        #[serde(with = "json_f64")]
        aggregate: f64,
        /// Bins in the profile, carried so the
        /// message states the span rather than assuming the reader knows it.
        n_bins: usize,
        /// Leading bins the `prefix` mean spans.
        n_prefix_bins: usize,
    },
    /// Sweeps in which every particle scored zero observation density at some
    /// observation window, so the filter weight vector there could not be
    /// sampled. Distinct from `DegenerateAncestorSampling`, which is about the
    /// ancestor weights: that one says no particle could reach the reference,
    /// this one says no particle in that sweep explained the data.
    ///
    /// Reported rather than fatal (`pgas::WeightCollapse` carries the
    /// argument), so this is the only place a run says the sweeps happened.
    FilterWeightCollapse {
        /// Sweeps with at least one collapsed observation window.
        n_sweeps: usize,
        /// Sweeps examined, so the rate is readable.
        n_total_sweeps: usize,
        /// Collapsed observation windows summed over those sweeps.
        n_windows: usize,
    },
    /// Observations at which the conditional filter's effective sample size,
    /// averaged over the retained sweeps, is below a small fraction of the
    /// particle count. Distinct from `FilterWeightCollapse`: there every
    /// weight was zero, here the weights are finite and one or a few
    /// particles carry all of the mass, which `min_alive` reads as the
    /// full swarm. The following resample copies those few particles into
    /// every slot, so the path through that observation is drawn from a
    /// handful of candidates, sweep after sweep.
    ///
    /// One finding per method run over the pooled profile; the threshold and its
    /// argument live with the accumulator (`cli::fit::filter_ess`).
    FilterStarved {
        /// Observations whose mean ESS is below the bar.
        n_starved: usize,
        /// Observations scored by at least one retained sweep.
        n_obs: usize,
        /// Particles per sweep.
        n_particles: usize,
        /// The bar: the fraction of `n_particles` a mean ESS is under.
        #[serde(with = "json_f64")]
        starved_below: f64,
        /// The worst observation's time, mean ESS and smallest ESS.
        #[serde(with = "json_f64")]
        worst_time: f64,
        #[serde(with = "json_f64")]
        worst_mean: f64,
        #[serde(with = "json_f64")]
        worst_min: f64,
    },
    GammaDensityDisabled {
        reason: String,
    },

    // ── PMMH ─────────────────────────────────────────────────────
    AcceptanceRateUnhealthy {
        #[serde(with = "json_f64")]
        rate: f64,
        param: Option<String>,
        /// Which θ-move kernel produced the rate: the healthy band is
        /// kernel-specific ([`AcceptanceKernel::healthy_band`]; for a NUTS
        /// block ≈0.8 is the target, not a failure). Serialized so
        /// diagnostics.json readers can key on it too.
        kernel: AcceptanceKernel,
        /// The chain whose rate it is; `None` for a rate pooled across chains
        /// or an entry that does not record it.
        #[serde(default)]
        chain_id: Option<usize>,
        /// The healthy band the rate fell outside, as fractions: `kernel`'s
        /// [`AcceptanceKernel::healthy_band`], recorded so a reader has the
        /// numbers without parsing the message, which is rendered from them.
        /// `None` on an entry that does not record the band: that entry is
        /// read, and printed as the message it stored
        /// ([`render_findings_entry`]); no band is guessed for it.
        #[serde(default, skip_serializing_if = "Option::is_none", with = "json_f64::option")]
        band_lo: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none", with = "json_f64::option")]
        band_hi: Option<f64>,
    },
    /// A PMMH chain's adaptive proposal scale sat at its lower bound
    /// (`pmmh::LOG_SCALE_MIN`) for some of its warm-up: no scale reached the
    /// target acceptance, so the kept draws were proposed far narrower than the
    /// posterior.
    ScaleAtFloor {
        chain_id: usize,
        steps_at_floor: usize,
        warmup_steps: usize,
        #[serde(with = "json_f64")]
        target_accept: f64,
    },
    /// A PMMH chain finished warm-up with its scale far from the λ = 1
    /// optimum without reaching the floor (`pmmh::scale_is_far_from_optimum`).
    ScaleFarFromOptimum {
        chain_id: usize,
        #[serde(with = "json_f64")]
        final_scale: f64,
    },

    // ── Parameters ───────────────────────────────────────────────
    ParamNearBound {
        param: String,
        #[serde(with = "json_f64")]
        value: f64,
        #[serde(with = "json_f64")]
        bound: f64,
        bound_type: String,
    },
    ProfileCIUnbounded {
        param: String,
        direction: String,
    },
    FlatProfile {
        param: String,
        #[serde(with = "json_f64")]
        curvature: f64,
    },
    AutoRwSd {
        param: String,
        #[serde(with = "json_f64")]
        rw_sd: f64,
    },
    CompressedLogitPosition {
        param: String,
        #[serde(with = "json_f64")]
        z: f64,
    },
    AutoRwSdNoConsensus {
        n_good: usize,
        n_total: usize,
    },

    // ── Cooling / IF2 ────────────────────────────────────────────
    CoolingExhausted {
        exhausted_at_iter: usize,
        total_iters: usize,
        #[serde(with = "json_f64")]
        rw_fraction_at_exhaustion: f64,
    },

    // ── Observation Model ────────────────────────────────────────
    ObsModelMismatch {
        #[serde(with = "json_f64")]
        obs_time: f64,
        #[serde(with = "json_f64")]
        observed: f64,
        #[serde(with = "json_f64")]
        predicted_mean: f64,
        #[serde(with = "json_f64")]
        n_sigma: f64,
    },
    ZeroRateNonzeroFlow {
        transition: String,
        flow: u64,
    },

    // ── Resume ───────────────────────────────────────────────────
    ResumeConfigMismatch {
        expected: String,
        found: String,
    },
    ResumeParamMissing {
        param: String,
    },
}

/// The chain-agreement value above which a `RhatHigh` / `ConvergenceIncomplete`
/// finding is an **error** rather than a warning.
///
/// This is the severity ladder, and it is deliberately not the band a renderer
/// glyphs against (`score::convergence::RhatBand`, keyed on the threshold
/// camdl certifies at) nor the band the refine gate refuses at
/// (`GateConfig::a_thresh`). "May this fit be reported as converged", "does
/// this finding stop a run", and "which glyph goes in this cell" are three
/// questions; one constant answering all three would move all three together.
pub const CONVERGENCE_ERROR_SEVERITY: f64 = 1.5;

/// Below this magnitude a non-zero starting value is printed in scientific
/// notation. `{:.4}` leaves under one significant digit of anything smaller,
/// which is the range the rates in these models live in.
const START_VALUE_SMALL: f64 = 1e-3;

/// At or above this magnitude a starting value is printed in scientific
/// notation. `{:.4}` on a population-sized number is six digits of integer
/// part followed by four decimals nobody set.
const START_VALUE_LARGE: f64 = 1e5;

/// How many times less a step in z moves θ at coordinate `z` of an interval map
/// than at its midpoint: dθ/dz is (hi − lo)·σ(z)σ(−z), a quarter of the width
/// at z = 0, so the ratio is 1/(4σ(z)σ(−z)). The log-interval map's dθ/dz
/// carries a further factor θ/θ_mid, so the ratio there is scaled by θ_mid/θ,
/// which the message names.
fn compression_factor(z: f64) -> f64 {
    let s = 1.0 / (1.0 + (-z.abs()).exp());
    1.0 / (4.0 * s * (1.0 - s))
}

/// A chain's starting value as the `BadInit` line should print it: scientific
/// notation where four fixed decimals would hide the number, plain decimals
/// otherwise.
///
/// `{:.4}` alone is not a rendering of a rate: starts of `6.678e-5`,
/// `1.375e-4` and `5.922e-5` all print `0.0001`, the same string as one
/// another and as a true value of 1e-4, on the one line a reader consults to
/// judge whether the start was sane, so an ordinary bad-start refusal reads
/// as a refusal at the truth.
pub fn format_start_value(v: f64) -> String {
    let mag = v.abs();
    // A NaN `mag` is outside the range and takes the exponential branch;
    // `{:.4e}` and `{:.4}` render NaN and ±inf identically.
    if v != 0.0 && !(START_VALUE_SMALL..START_VALUE_LARGE).contains(&mag) {
        format!("{:.4e}", v)
    } else {
        format!("{:.4}", v)
    }
}

/// What a hint needs to know about the run around a finding, as opposed to
/// about the finding itself.
///
/// Advice that is wrong for the run is worse than no advice: a `BadInit` hint
/// to "treat the surviving chains as the result" is false in a run in which
/// every chain was refused. Anything a hint asserts about the run is read
/// from here, and the default asserts nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HintContext {
    /// Chains that finished and are in the pooled result, where the caller
    /// knows. `None` means the caller has no count to offer, and a hint that
    /// would depend on it is withheld rather than guessed.
    pub chains_completed: Option<usize>,
}

impl DiagnosticKind {
    pub fn severity(&self) -> Severity {
        match self {
            Self::InitialLoglikInfinite => Severity::Error,
            Self::PerturbedSwarmInfeasible { .. } => Severity::Error,
            Self::BadInit { .. } => Severity::Error,
            Self::RhatHigh { rhat, .. } if *rhat > CONVERGENCE_ERROR_SEVERITY => Severity::Error,
            Self::RhatHigh { .. } => Severity::Warning,
            Self::ConvergenceIncomplete { max_chain_agreement, .. }
                if *max_chain_agreement > CONVERGENCE_ERROR_SEVERITY => Severity::Error,
            Self::ConvergenceIncomplete { .. } => Severity::Warning,
            Self::DivergentTransitions { .. } => Severity::Warning,
            Self::ChainFrozen { .. } => Severity::Error,
            Self::ChainLoglikDiffers { .. } => Severity::Warning,
            Self::LowESS { ess_fraction, .. } if *ess_fraction < 0.05 => Severity::Error,
            Self::LowESS { .. } => Severity::Warning,
            Self::LowESSAtMLE { ess_min, n_particles, .. }
                if *ess_min < (*n_particles as f64 * 0.05) => Severity::Error,
            Self::LowESSAtMLE { .. } => Severity::Warning,
            Self::MaxTreeDepthHits { pct, .. } if *pct > 50.0 => Severity::Error,
            Self::MaxTreeDepthHits { .. } => Severity::Warning,
            Self::AutoRwSd { .. } => Severity::Info,
            Self::AutoRwSdNoConsensus { .. } => Severity::Warning,
            Self::CompressedLogitPosition { .. } => Severity::Warning,
            Self::ZeroRateNonzeroFlow { .. } => Severity::Warning,
            Self::ResumeConfigMismatch { .. } => Severity::Error,
            Self::ResumeParamMissing { .. } => Severity::Warning,
            Self::AcceptanceRateUnhealthy { rate, kernel, .. }
                if !(kernel.error_band().0..=kernel.error_band().1).contains(rate) => Severity::Error,
            Self::AcceptanceRateUnhealthy { .. } => Severity::Warning,
            Self::ScaleAtFloor { .. } | Self::ScaleFarFromOptimum { .. } => Severity::Warning,
            // Never an error, at any gradient. The threshold behind it is a
            // midpoint of the statistic's own range and not a calibrated bar
            // (see `cli::fit::path_renewal::COALESCENCE_GRADIENT`), so it must
            // not be able to stop a run: it is a pointer at the profile, which
            // is the actual diagnostic.
            Self::PathRenewalCoalesced { .. } => Severity::Warning,
            _ => Severity::Warning,
        }
    }

    pub fn render(&self) -> String {
        match self {
            // `{:.3}` on the threshold, not `{:.1}`: every value in the band
            // camdl cares about — 1.01, 1.05, 1.1 — rounds to "1.0" at one
            // decimal, so the reader could not tell which bar was applied.
            // Name the statistic too: R̂ is the rank-normalized split
            // statistic of Vehtari et al. (2021), not the classic Gelman &
            // Rubin one, and the two can disagree substantially on a fit whose
            // chains drift.
            Self::RhatHigh { param, rhat, threshold } =>
                format!("rank-normalized split R̂ for '{}' is {:.3} \
                         (threshold {:.3}). Chain estimates have not \
                         converged.", param, rhat, threshold),
            Self::MultimodalLikelihood { ll_spread, max_chain_agreement } =>
                format!("Likelihood surface may be multimodal: \
                         loglik spread={:.1}, max Â={:.2}.", ll_spread, max_chain_agreement),
            Self::ConvergenceIncomplete { max_chain_agreement, n_unconverged, n_total } =>
                format!("{}/{} parameters have Â > 1.1 (max {:.2}).",
                    n_unconverged, n_total, max_chain_agreement),
            Self::LowESS { obs_time, ess, n_particles, .. } =>
                format!("ESS dropped to {:.0}/{} at t={:.0}.",
                    ess, n_particles, obs_time),
            Self::LowESSAtMLE { ess_mean, ess_min, n_particles } =>
                format!("ESS at MLE: mean={:.0}, min={:.0}/{}.",
                    ess_mean, ess_min, n_particles),
            Self::InitialLoglikInfinite =>
                "Initial log-likelihood is -inf at starting parameters.".into(),
            Self::PerturbedSwarmInfeasible { start_loglik, steps } => {
                let shown = steps.join(", ");
                format!(
                    "IF2's final estimate has log-likelihood -inf in every chain, but the start \
                     is finite (log-likelihood {start_loglik:.1}): the perturbed swarm left the \
                     region the data allow, so the perturbation is too large. Steps in each \
                     parameter's transformed coordinate: {shown}.")
            }
            Self::BadInit { chain_id, params, reason, .. } => {
                let pretty = params.iter()
                    .map(|(k, v)| format!("{}={}", k, format_start_value(*v)))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "Chain {} starting parameters were pathological — skipped. \
                     Reason: {}. Init: [{}].",
                    chain_id, reason, pretty,
                )
            }
            Self::If2FilteringFailure {
                n_failures, n_low_ess, n_iters_affected, n_iters_total, min_ess, ..
            } => format!(
                "IF2 continued through {n_failures} filtering-failure window(s) \
                 (ESS = 0, all live particles scored -inf) across \
                 {n_iters_affected}/{n_iters_total} iterations \
                 ({n_low_ess} additional low-ESS window(s), min ESS = {min_ess:.2})."
            ),
            Self::MaxTreeDepthHits { n_hits, n_sweeps, max_depth, .. } =>
                format!("{}/{} sweeps ({:.0}%) hit max tree depth {}.",
                    n_hits, n_sweeps,
                    *n_hits as f64 / *n_sweeps as f64 * 100.0, max_depth),
            Self::DivergentTransitions { n_divergent, n_sweeps } =>
                format!("{} divergent transitions in {} sweeps.",
                    n_divergent, n_sweeps),
            Self::ChainFrozen { n_draws, burn_in, n_steps, sampler, .. } =>
                chain_frozen_message(*n_draws, *burn_in, *n_steps, sampler),
            Self::ChainLoglikDiffers { column, diff, z, cutoff, .. } =>
                format!("mean {column} differs from the other chains' by {diff:+.2} nats \
                         (Z = {z:.1} > {cutoff:.2}), beyond what its standard error explains."),
            Self::DegenerateAncestorSampling { pct, .. } =>
                format!("Ancestor sampling degenerate at {:.1}% of substeps.", pct),
            Self::LowTrajectoryRenewal { renewal } =>
                format!("Trajectory renewal is {:.1}% — CSMC may not be mixing.",
                    renewal * 100.0),
            // Describes the shape and stops. Naming a mechanism here would be
            // false on the runs that fire with a healthy prefix, and the
            // contradiction would be visible against the prefix printed in the
            // same sentence.
            Self::PathRenewalCoalesced {
                prefix, gradient, first_bin, last_bin, aggregate, n_bins, n_prefix_bins,
            } =>
                format!(
                    "Trajectory renewal is concentrated at the end of the series: the \
                     first 1/{n_bins} of it renews in {:.1}% of sweeps and the last in \
                     {:.1}% (gradient {:.2}), while the aggregate reads {:.1}%. The mean \
                     over the first {n_prefix_bins} of {n_bins} bins is {:.1}%. The \
                     gradient reads only the two end bins, so it does not say which \
                     shape produced the rise: an early region flat and near zero is a \
                     coalesced conditional-SMC genealogy holding the early path at the \
                     reference, whereas a smooth monotone ramp is the ordinary finite \
                     coalescence depth of a long series. Read the profile.",
                    first_bin * 100.0, last_bin * 100.0, gradient, aggregate * 100.0,
                    prefix * 100.0),
            Self::FilterWeightCollapse { n_sweeps, n_total_sweeps, n_windows } =>
                format!("{}/{} sweeps had an observation window where every particle \
                         scored zero density ({} windows in total). The filter found no \
                         trajectory explaining the data at those parameters, and the \
                         sweep returned the reference.",
                    n_sweeps, n_total_sweeps, n_windows),
            Self::FilterStarved {
                n_starved, n_obs, n_particles, starved_below, worst_time, worst_mean, worst_min,
            } =>
                format!("At {}/{} observations the filter's mean ESS over the retained \
                         sweeps is below {:.0} of {} particles; the worst is t={:.0}: \
                         mean ESS {:.1}, minimum {:.1}. The resample there draws every \
                         particle from that handful, so the path through the \
                         observation is not being explored — and min_alive does not \
                         show it, because the other weights are finite.",
                    n_starved, n_obs, starved_below, n_particles,
                    worst_time, worst_mean, worst_min),
            Self::GammaDensityDisabled { reason } =>
                format!("Gamma density disabled: {}", reason),
            Self::AcceptanceRateUnhealthy { rate, param, kernel, band_lo, band_hi, .. } => {
                let target = if param.is_some() { "parameter" } else { "chain" };
                format!("{} acceptance rate {} is outside healthy range {}.",
                    target, fmt_rate(*rate), recorded_band_label(*kernel, *band_lo, *band_hi))
            }
            Self::ScaleAtFloor { steps_at_floor, warmup_steps, target_accept, .. } =>
                scale_at_floor_lines(&steps_at_floor.to_string(), *warmup_steps, *target_accept)
                    .join("\n"),
            Self::ScaleFarFromOptimum { final_scale, .. } =>
                scale_far_lines(*final_scale).join("\n"),
            Self::ParamNearBound { param, value, bound, bound_type } =>
                format!("'{}' = {} is near {} bound {} and may be on it. IF2 cannot \
                         place an estimate exactly on a bound; to test whether the maximum \
                         is on it, profile '{}', or refit with nl-sbplx (ODE backend only), \
                         which can.",
                    param, format_start_value(*value), bound_type, format_start_value(*bound),
                    param),
            Self::ProfileCIUnbounded { param, direction } =>
                format!("Profile CI for '{}' is unbounded {}.", param, direction),
            Self::FlatProfile { param, .. } =>
                format!("Profile for '{}' is flat — parameter may not be identifiable.",
                    param),
            Self::AutoRwSd { param, rw_sd } =>
                format!("Auto step for '{}': {:.4} in its transformed coordinate.", param, rw_sd),
            Self::CompressedLogitPosition { param, z } =>
                format!("'{}' starts at |z| = {:.1} > 2 in its transformed coordinate (an \
                         interval or log-interval map), near an end of its box: the map is \
                         compressed there, so a step in z moves it about {:.0}× less than \
                         the same step at the box's midpoint (on a log-interval map, further \
                         scaled by θ_mid/θ).",
                    param, z.abs(), compression_factor(*z)),
            Self::AutoRwSdNoConsensus { n_good, n_total } =>
                format!("Auto rw_sd: only {}/{} chains agree — no consensus.",
                    n_good, n_total),
            Self::CoolingExhausted { exhausted_at_iter, total_iters, .. } =>
                format!("Cooling exhausted at iteration {}/{} — \
                         perturbations are near-zero for remaining iterations.",
                    exhausted_at_iter, total_iters),
            Self::ObsModelMismatch { obs_time, observed, predicted_mean, n_sigma } =>
                format!("Obs at t={:.0}: observed={:.0}, predicted={:.0} ({:.1}σ away).",
                    obs_time, observed, predicted_mean, n_sigma),
            Self::ZeroRateNonzeroFlow { transition, flow } =>
                format!("Transition '{}' has rate=0 but flow={}. Add iota.",
                    transition, flow),
            Self::ResumeConfigMismatch { .. } =>
                "Resume config hash mismatch — model/data/priors changed.".into(),
            Self::ResumeParamMissing { param } =>
                format!("Parameter '{}' not found in resume state.", param),
        }
    }

    /// Advice to print under this finding, given what `ctx` says about the run
    /// it came from. A hint whose truth depends on the run and cannot be
    /// established from `ctx` is omitted.
    pub fn hints(&self, ctx: HintContext) -> Vec<&'static str> {
        match self {
            Self::LowESSAtMLE { .. } => vec![
                "Increase particles",
                "Estimate overdispersion (sigma_se) if fixed",
                "Check observation model matches data scale",
            ],
            Self::MultimodalLikelihood { .. } => vec![
                "Run more chains to sample both basins",
                "Set start values near the known basin",
                "Narrow parameter bounds to exclude the wrong basin",
            ],
            Self::InitialLoglikInfinite => vec![
                "Check starting values are within parameter bounds",
                "Run with --verbosity debug for per-substep diagnostics",
            ],
            Self::PerturbedSwarmInfeasible { .. } => vec![
                "Give a smaller step, in z, to the parameters the data constrain most",
                "chain_N/parameter_traces.tsv shows where each chain's estimate went",
            ],
            Self::BadInit { .. } => {
                let mut hints = vec![
                    "Inspect chain_starts.tsv to see which init was used",
                    "If a start sits on a parameter bound, draw the starts \
                     inside the bounds instead; consider --starts lhs",
                ];
                // Only when a chain actually finished: in a run in which every
                // chain was refused, this line would point at survivors that
                // do not exist, once per refusal.
                if ctx.chains_completed.is_some_and(|n| n >= 1) {
                    hints.push(
                        "Other chains in this run completed normally; treat \
                         the surviving chains as the result");
                }
                hints
            }
            Self::If2FilteringFailure { .. } => vec![
                "The perturbed loglik trace omits filtering-failure windows; trust the post-hoc clean-eval loglik",
                "Increase particles or check observation overdispersion if failures persist into late iterations",
            ],
            Self::MaxTreeDepthHits { .. } => vec![
                "Increase max_treedepth in [pgas] config",
                "Consider reparameterizing correlated parameters",
            ],
            Self::DivergentTransitions { .. } => vec![
                "Reduce NUTS step size",
                "Reparameterize (e.g., non-centered parameterization)",
            ],
            Self::ChainFrozen { sampler: FrozenSampler::Nuts { .. }, .. } => vec![
                "Lengthen the warm-up (`burn_in`) so the step-size adaptation can settle; \
                 the step_size and accept_stat columns of the chain's trace.tsv show where \
                 the warm-up left it",
                "Raise `particles`. On the fixtures of gh#1032, burn_in = 10 with 20 \
                 particles froze both chains, and burn_in = 100 with 50 particles moved θ \
                 on 88-100% of post-burn-in sweeps",
                "`fit summary --exclude-chains <chain>` shows the fit without this chain; \
                 nothing excludes it automatically",
            ],
            Self::ChainLoglikDiffers { .. } => vec![
                "This can indicate a chain sampling another region of the posterior (a \
                 side mode, or a ridge along a weakly identified parameter) or one that \
                 has not mixed; compare its per-chain posterior with the others'",
            ],
            Self::ChainFrozen { sampler: FrozenSampler::RandomWalk, .. } => vec![
                "Read the chain's warm-up record and the `accepted` column of its trace.tsv",
                "Under a particle-filter likelihood (pmmh) the spread of the log-likelihood \
                 estimate caps acceptance: raise the particle count, aiming for a \
                 log-likelihood standard deviation near 1 at the mode",
                "`fit summary --exclude-chains <chain>` shows the fit without this chain; \
                 nothing excludes it automatically",
            ],
            Self::ZeroRateNonzeroFlow { .. } => vec![
                "Add a seeding term (iota) to the rate expression",
            ],
            Self::CompressedLogitPosition { .. } => vec![
                "Start nearer the middle of the box, or give the parameter a larger step in z",
                "Widen parameter bounds if scientifically justified",
            ],
            Self::PathRenewalCoalesced { .. } => vec![
                "Read the whole profile before concluding anything: \
                 `path_renewal.bins` in pgas_summary.json, or `renewal_b0 … \
                 renewal_b9` in each chain's trace.tsv, one column per tenth of \
                 the substep series. Flat and near zero across the early bins is \
                 a coalesced genealogy; a smooth monotone ramp is not",
                "If the early bins are flat and near zero, raise the particle \
                 count. On a matched probe that changed nothing else, four times \
                 the particles roughly tripled renewal over the early bins, so \
                 the frozen prefix there was particle-limited",
                "After changing the particle count, re-read the PROFILE and the \
                 AGGREGATE, not the gradient. Holding model, data and sweeps \
                 fixed while raising N 100 → 400 → 1600 on one model family moved \
                 the gradient 0.81 → 0.86 → 0.90 — the wrong way — while the \
                 aggregate improved. The gradient is a shape, not a progress bar",
                "Read `as_accept` beside it — it says whether the ancestor-sampling \
                 splice is contributing to renewal at all, or whether the profile \
                 is coming from the filter alone",
            ],
            Self::FilterWeightCollapse { .. } => vec![
                "Read collapsed_windows and min_alive in the chain's trace.tsv \
                 to see which sweeps searched and which did not",
                "A zero-density window is usually an observation the model \
                 cannot reach: check for a projection of exactly 0 scored \
                 against a positive count",
                "Increase particles so the swarm can reach the observation",
            ],
            Self::FilterStarved { .. } => vec![
                "Read filter_ess.tsv in the method directory: one row per chain \
                 and observation, mean and minimum ESS over the retained sweeps. \
                 The trough names the data row",
                "Look at that observation in the data before touching the model: \
                 a count re-issued as zero, a revision, a stream switching \
                 definition mid-series. Starvation at one observation is usually \
                 a data point the model cannot reach, not a particle budget",
                "If the observation is real, the observation model is too tight \
                 there: an overdispersed or zero-inflated stream, or a wider \
                 reporting noise, gives the particles a density to survive on",
                "More particles help only when the ESS scales with them. Compare \
                 the mean ESS at that observation across two particle counts; if \
                 it stays at a handful, the swarm is not the limit",
            ],
            _ => vec![],
        }
    }
}

/// The `ScaleAtFloor` sentence, with `steps` the floor-step count (or counts,
/// joined) and `warmup_steps` the window they are counted in.
fn scale_at_floor_lines(steps: &str, warmup_steps: usize, target_accept: f64) -> Vec<String> {
    let lam = crate::inference::pmmh::LOG_SCALE_MIN.exp();
    let ran = warmup_steps.max(1);
    let target_pct = target_accept * 100.0;
    vec![
        format!("the adaptive proposal scale sat at its lower bound (lambda = {lam:.1e})"),
        format!("for {steps} of {ran} warm-up steps: no scale reached the"),
        format!("{target_pct:.1}% target acceptance, so the proposal is far narrower"),
        "than the posterior and the draws taken under the frozen kernel do".to_string(),
        "not cover it. Under a particle-filter likelihood the attainable".to_string(),
        "acceptance is capped by the spread of log L-hat, so raise the".to_string(),
        "particle count (aim for a log-likelihood standard deviation near 1".to_string(),
        "at the mode). A longer chain will not help.".to_string(),
    ]
}

/// The `ChainFrozen` sentence, without the chain label `render_entry` puts in
/// front of it: what the chain's draws are, then what its sampler recorded.
fn chain_frozen_message(n_draws: usize, burn_in: usize, n_steps: usize, sampler: &FrozenSampler) -> String {
    let observed = format!(
        "took no step after burn-in: all {n_draws} retained draws are one parameter vector, \
         a point mass where the chain stood when warm-up ended, not a sample from the \
         posterior.");
    let why = match sampler {
        FrozenSampler::Nuts { step_size, n_divergent } => {
            let at = match step_size {
                Some(h) => format!("step size {}", format_start_value(*h)),
                None => "step size (not recorded)".to_string(),
            };
            let diverged = if *n_divergent == n_steps {
                format!("Every one of its {n_steps} post-burn-in NUTS steps diverged")
            } else {
                format!("{n_divergent} of its {n_steps} post-burn-in NUTS steps diverged and \
                         none of the others moved θ")
            };
            format!(" {diverged}, at the {at} that adaptation ended on after burn_in = {burn_in} \
                     sweeps: the warm-up ended on a step size at which the sampler does not move.")
        }
        FrozenSampler::RandomWalk => format!(
            " None of its {n_steps} post-burn-in proposals was accepted (burn_in = {burn_in})."),
    };
    observed + &why
}

/// The `ScaleFarFromOptimum` sentence.
fn scale_far_lines(final_scale: f64) -> Vec<String> {
    let (factor, direction) = if final_scale < 1.0 {
        (1.0 / final_scale, "narrower")
    } else {
        (final_scale, "wider")
    };
    vec![
        format!("the chain sampled at lambda = {final_scale:.3e}, a proposal {factor:.0}x"),
        format!("{direction} than the posterior covariance it scales (lambda = 1 is"),
        "the optimum by construction, from the 2.38^2/d factor). Posterior".to_string(),
        "traversal time scales as lambda^-2, so these draws are correlated".to_string(),
        "far more strongly than the chain length suggests: check R-hat and".to_string(),
        "ESS before reading them as a posterior. Under a particle-filter".to_string(),
        "likelihood a scale far below 1 is estimator noise rather than".to_string(),
        "proposal tuning — raise the particle count.".to_string(),
    ]
}

/// Whether findings may print as one entry, and with what identity.
///
/// Findings print merged only when their keys are equal. The identity holds
/// everything the shared sentence states; the per-chain values are never part
/// of it and are printed beside their chain ids instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MergeKey {
    /// Printed on its own: every variant whose detail is per-chain prose, or
    /// that is not about a chain.
    Never,
    Group { variant: &'static str, identity: Vec<(&'static str, String)> },
}

/// `a`, `a and b`, `a, b and c`.
fn join_and(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [init @ .., last] => format!("{} and {last}", init.join(", ")),
    }
}

impl DiagnosticKind {
    /// The chain the finding is about, when it is about one.
    pub fn chain(&self) -> Option<usize> {
        match self {
            Self::BadInit { chain_id, .. }
            | Self::If2FilteringFailure { chain_id, .. }
            | Self::ScaleAtFloor { chain_id, .. }
            | Self::ScaleFarFromOptimum { chain_id, .. } => Some(*chain_id),
            Self::AcceptanceRateUnhealthy { chain_id, .. } => *chain_id,
            Self::ChainFrozen { chain_id, .. }
            | Self::ChainLoglikDiffers { chain_id, .. } => Some(*chain_id),
            _ => None,
        }
    }

    /// Whether the kind carries every value its sentence is rendered from.
    /// False for an `acceptance_rate_unhealthy` entry that does not record
    /// its band, which is printed as the message it stored.
    pub fn rerenders(&self) -> bool {
        !matches!(self,
            Self::AcceptanceRateUnhealthy { band_lo: None, .. }
            | Self::AcceptanceRateUnhealthy { band_hi: None, .. })
    }

    /// Whether the printed entry names the finding's chain in front of the
    /// sentence. False for `BadInit`, whose sentence names it itself.
    fn labelled_by_chain(&self) -> bool {
        !matches!(self, Self::BadInit { .. }) && self.chain().is_some()
    }

    /// Exhaustive: a new variant does not compile until it decides.
    pub fn merge_key(&self) -> MergeKey {
        match self {
            Self::AcceptanceRateUnhealthy {
                rate, param, kernel, chain_id: Some(_), band_lo: Some(band_lo), band_hi: Some(band_hi),
            } => {
                let side = if *rate < *band_lo { "below" } else { "above" };
                let mut identity = vec![
                    ("side", side.to_string()),
                    ("kernel", format!("{kernel:?}")),
                    ("band", band_label(*kernel, *band_lo, *band_hi)),
                    // One icon per entry: a warning-level and an error-level
                    // rate do not share one.
                    ("severity", format!("{:?}", self.severity())),
                ];
                if let Some(p) = param {
                    identity.push(("param", p.clone()));
                }
                MergeKey::Group { variant: "AcceptanceRateUnhealthy", identity }
            }
            Self::ScaleAtFloor { warmup_steps, target_accept, .. } => MergeKey::Group {
                variant: "ScaleAtFloor",
                identity: vec![
                    ("warmup_steps", warmup_steps.to_string()),
                    ("target", format!("{:.1}", target_accept * 100.0)),
                ],
            },
            // An entry with no recorded band prints alone, as it was stored.
            Self::AcceptanceRateUnhealthy { chain_id: None, .. }
            | Self::AcceptanceRateUnhealthy { band_lo: None, .. }
            | Self::AcceptanceRateUnhealthy { band_hi: None, .. }
            | Self::ScaleFarFromOptimum { .. }
            | Self::RhatHigh { .. }
            | Self::MultimodalLikelihood { .. }
            | Self::ConvergenceIncomplete { .. }
            | Self::LowESS { .. }
            | Self::LowESSAtMLE { .. }
            | Self::InitialLoglikInfinite
            | Self::PerturbedSwarmInfeasible { .. }
            | Self::BadInit { .. }
            | Self::If2FilteringFailure { .. }
            | Self::MaxTreeDepthHits { .. }
            | Self::DivergentTransitions { .. }
            | Self::ChainFrozen { .. }
            | Self::ChainLoglikDiffers { .. }
            | Self::DegenerateAncestorSampling { .. }
            | Self::LowTrajectoryRenewal { .. }
            | Self::PathRenewalCoalesced { .. }
            | Self::FilterWeightCollapse { .. }
            | Self::FilterStarved { .. }
            | Self::GammaDensityDisabled { .. }
            | Self::ParamNearBound { .. }
            | Self::ProfileCIUnbounded { .. }
            | Self::FlatProfile { .. }
            | Self::AutoRwSd { .. }
            | Self::CompressedLogitPosition { .. }
            | Self::AutoRwSdNoConsensus { .. }
            | Self::CoolingExhausted { .. }
            | Self::ObsModelMismatch { .. }
            | Self::ZeroRateNonzeroFlow { .. }
            | Self::ResumeConfigMismatch { .. }
            | Self::ResumeParamMissing { .. } => MergeKey::Never,
        }
    }
}

/// [`render_entry`] for findings as recorded. An entry missing a field its
/// sentence is rendered from (an `acceptance_rate_unhealthy` without its
/// band) prints the message it stored, as written, with the chain
/// label in front as any other entry has; it never merges
/// ([`DiagnosticKind::merge_key`]), so it is always alone.
pub fn render_findings_entry(group: &[&Diagnostic]) -> String {
    match group {
        [d] if !d.kind.rerenders() => match d.kind.chain() {
            Some(c) if d.kind.labelled_by_chain() => format!("chain {c}: {}", d.message),
            _ => d.message.clone(),
        },
        _ => render_entry(&group.iter().map(|d| &d.kind).collect::<Vec<_>>()),
    }
}

/// The printed text of one entry: findings that share a [`MergeKey::Group`]
/// key (or one finding alone), in the order given.
///
/// One finding prints its own sentence, with `chain k: ` in front when it is
/// about a chain its sentence does not name. Several print as one sentence
/// naming every chain, its values joined in chain order: `chains 0, 1: chain
/// acceptance rates 0.050% and 0.10% are outside …`. A multi-line sentence
/// keeps its line breaks.
pub fn render_entry(group: &[&DiagnosticKind]) -> String {
    let [first, ..] = group else { return String::new() };
    if group.len() == 1 {
        return match first.chain() {
            Some(c) if first.labelled_by_chain() => format!("chain {c}: {}", first.render()),
            _ => first.render(),
        };
    }
    let chains: Vec<String> = group.iter()
        .map(|k| k.chain().map_or_else(|| "?".to_string(), |c| c.to_string()))
        .collect();
    let label = format!("chains {}", chains.join(", "));
    match first {
        DiagnosticKind::AcceptanceRateUnhealthy { param, kernel, band_lo, band_hi, .. } => {
            let rates: Vec<String> = group.iter()
                .filter_map(|k| match k {
                    DiagnosticKind::AcceptanceRateUnhealthy { rate, .. } => Some(fmt_rate(*rate)),
                    _ => None,
                })
                .collect();
            let target = if param.is_some() { "parameter" } else { "chain" };
            format!("{label}: {target} acceptance rates {} are outside healthy range {}.",
                join_and(&rates), recorded_band_label(*kernel, *band_lo, *band_hi))
        }
        DiagnosticKind::ScaleAtFloor { warmup_steps, target_accept, .. } => {
            let steps: Vec<String> = group.iter()
                .filter_map(|k| match k {
                    DiagnosticKind::ScaleAtFloor { steps_at_floor, .. } => Some(steps_at_floor.to_string()),
                    _ => None,
                })
                .collect();
            format!("{label}: {}",
                scale_at_floor_lines(&join_and(&steps), *warmup_steps, *target_accept).join("\n"))
        }
        // Only the variants above have a group key; anything else reaching
        // here is printed one by one rather than misrendered.
        _ => group.iter().map(|k| render_entry(&[*k])).collect::<Vec<_>>().join("\n"),
    }
}

/// Hands each finding to its observer as it is pushed.
type Observer = Box<dyn Fn(&Diagnostic) + Send + Sync>;

/// Accumulates diagnostics during an inference run.
/// Thread-safe via Mutex.
pub struct DiagnosticCollector {
    diagnostics: std::sync::Mutex<Vec<Diagnostic>>,
    method: String,
    observer: Option<Observer>,
}

impl DiagnosticCollector {
    /// `method` is the inference method's own name (`"pgas"`, `"nuts"`,
    /// `Algorithm::method_name()`).
    pub fn new(method: &str) -> Self {
        DiagnosticCollector {
            diagnostics: std::sync::Mutex::new(Vec::new()),
            method: method.into(),
            observer: None,
        }
    }

    /// A collector that also hands each finding to `observer` as it is
    /// pushed, from whichever thread pushes it: how a run records its
    /// findings live (the CLI's `events.jsonl`) without the library knowing
    /// where they go. The observer is called in push order, under the same
    /// lock that orders [`snapshot`](Self::snapshot), so the two agree.
    pub fn with_observer(method: &str, observer: impl Fn(&Diagnostic) + Send + Sync + 'static) -> Self {
        DiagnosticCollector { observer: Some(Box::new(observer)), ..Self::new(method) }
    }

    pub fn push(&self, kind: DiagnosticKind) {
        let severity = kind.severity();
        let message = kind.render();
        let diag = Diagnostic {
            kind,
            severity,
            message,
            method: self.method.clone(),
        };
        let mut held = self.diagnostics.lock().unwrap();
        if let Some(observe) = &self.observer {
            observe(&diag);
        }
        held.push(diag);
    }

    /// The findings so far, in push order, without removing them.
    pub fn snapshot(&self) -> Vec<Diagnostic> {
        self.diagnostics.lock().unwrap().clone()
    }

    pub fn drain(&self) -> Vec<Diagnostic> {
        std::mem::take(&mut *self.diagnostics.lock().unwrap())
    }

    pub fn has_errors(&self) -> bool {
        self.diagnostics.lock().unwrap().iter()
            .any(|d| d.severity == Severity::Error)
    }

    pub fn has_warnings(&self) -> bool {
        self.diagnostics.lock().unwrap().iter()
            .any(|d| d.severity != Severity::Info)
    }

    /// Write diagnostics to a JSON file.
    pub fn write_json(&self, path: &str) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(
            &*self.diagnostics.lock().unwrap()
        )?;
        std::fs::write(path, json)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An `acceptance_rate_unhealthy` finding at `rate`, whether or not the
    /// rate is in the band (the emitter, `acceptance_diagnostic`, makes one
    /// only when it is not), carrying `kernel`'s band as the emitter does.
    fn unhealthy(rate: f64, param: Option<String>, kernel: AcceptanceKernel) -> DiagnosticKind {
        let (band_lo, band_hi) = kernel.healthy_band();
        DiagnosticKind::AcceptanceRateUnhealthy {
            rate, param, kernel, chain_id: None, band_lo: Some(band_lo), band_hi: Some(band_hi),
        }
    }

    /// An observer sees every finding, from every pushing thread, in the
    /// order `snapshot` keeps them.
    #[test]
    fn an_observer_sees_each_finding_in_push_order() {
        use std::sync::{Arc, Mutex};
        let seen: Arc<Mutex<Vec<String>>> = Arc::default();
        let c = {
            let seen = seen.clone();
            DiagnosticCollector::with_observer("pmmh", move |d| seen.lock().unwrap().push(d.message.clone()))
        };
        std::thread::scope(|s| {
            for chain_id in 0..4 {
                let c = &c;
                s.spawn(move || c.push(DiagnosticKind::ScaleFarFromOptimum { chain_id, final_scale: 9.0 }));
            }
        });
        c.push(DiagnosticKind::InitialLoglikInfinite);
        let kept: Vec<String> = c.snapshot().into_iter().map(|d| d.message).collect();
        assert_eq!(kept.len(), 5);
        assert_eq!(*seen.lock().unwrap(), kept);
    }

    fn bad_init(param: &str, value: f64) -> DiagnosticKind {
        DiagnosticKind::BadInit {
            chain_id: 1,
            params: std::collections::BTreeMap::from([(param.to_string(), value)]),
            reason: "ESS collapsed".into(),
            attempts: Vec::new(),
        }
    }

    /// gh#880. The three chains of gh#876 started at 6.678e-5, 1.375e-4 and
    /// 5.922e-5 — a 33-41% spread — and `{:.4}` printed `mu=0.0001` for every
    /// one of them, and for the true value they were being compared against.
    /// The line exists to let a reader judge the start, so three different
    /// starts must read as three different numbers.
    #[test]
    fn three_nearby_small_rates_render_as_three_different_values() {
        let rendered: Vec<String> = [6.678e-5, 1.375e-4, 5.922e-5]
            .iter()
            .map(|&v| bad_init("mu", v).render())
            .collect();
        for (i, a) in rendered.iter().enumerate() {
            for b in rendered.iter().skip(i + 1) {
                assert_ne!(a, b,
                    "two chains that started at different rates must not \
                     render identically:\n  {a}\n  {b}");
            }
            assert!(!a.contains("mu=0.0001"),
                "a rate below 1e-3 must not collapse to four fixed \
                 decimals: {a}");
        }
        assert!(rendered[0].contains("mu=6.6780e-5"),
            "the value the chain ran from must be legible: {}", rendered[0]);
    }

    /// gh#781: the record's `chain_id` is the number the prose prints and the
    /// number `chain_starts.tsv`, `progress.json` and the `chain_N/`
    /// directories use. A renderer that adds one to the stored field would
    /// leave the JSON a reader parses one behind the sentence beside it.
    #[test]
    fn the_rendered_chain_number_is_the_recorded_one() {
        let d = DiagnosticKind::BadInit {
            chain_id: 4,
            params: std::collections::BTreeMap::from([("mu".to_string(), 0.3)]),
            reason: "ESS collapsed".into(),
            attempts: Vec::new(),
        };
        assert!(d.render().starts_with("Chain 4 "),
            "the prose must name the chain the record names: {}", d.render());
    }

    /// The same rule must leave ordinary-magnitude values alone — a
    /// probability or a fraction reads worse in scientific notation, and the
    /// only reason to move a value is that fixed decimals would hide it.
    #[test]
    fn an_ordinary_magnitude_start_keeps_four_fixed_decimals() {
        let m = bad_init("rho", 0.3).render();
        assert!(m.contains("rho=0.3000"),
            "0.3 must render as 0.3000, not in scientific notation: {m}");
        // Zero is not "below 1e-3" for this purpose: `0.0000e0` is noise.
        let m = bad_init("iota", 0.0).render();
        assert!(m.contains("iota=0.0000"), "zero renders plainly: {m}");
    }

    /// gh#880. In the run that motivated this, no chain completed and the
    /// hint told the reader three times to "treat the surviving chains as the
    /// result". The claim is about the run, not the finding, so it is made
    /// only when the caller says at least one chain finished.
    #[test]
    fn the_surviving_chains_hint_needs_a_surviving_chain() {
        let bad = bad_init("mu", 1e-4);
        let survivors = |h: &[&'static str]| {
            h.iter().any(|s| s.contains("surviving chains"))
        };
        assert!(!survivors(&bad.hints(HintContext { chains_completed: Some(0) })),
            "no chain completed — the hint must not claim survivors");
        assert!(!survivors(&bad.hints(HintContext::default())),
            "an unknown chain count is not evidence of a survivor");
        assert!(survivors(&bad.hints(HintContext { chains_completed: Some(1) })),
            "one chain completed — the hint is the right advice and must fire");
        // The advice that does not depend on the run is unconditional.
        for ctx in [HintContext::default(), HintContext { chains_completed: Some(0) }] {
            assert!(bad.hints(ctx).iter().any(|h| h.contains("chain_starts.tsv")),
                "the chain_starts.tsv pointer holds whatever the run did");
        }
    }

    /// gh#899. Every hint has to name a flag the CLI still accepts. `--init`
    /// was removed when chain starts became a `--starts` rule, and `camdl fit
    /// run --init lhs` is now refused at parse, so a hint recommending it
    /// sends the reader to an error instead of a remedy.
    #[test]
    fn no_hint_recommends_a_removed_flag() {
        let bad = bad_init("mu", 1e-4);
        for ctx in [
            HintContext::default(),
            HintContext { chains_completed: Some(0) },
            HintContext { chains_completed: Some(3) },
        ] {
            for h in bad.hints(ctx) {
                assert!(!h.contains("--init"),
                    "`--init` was removed — this hint recommends a flag the \
                     CLI refuses to parse: {h}");
            }
        }
        assert!(bad.hints(HintContext::default()).iter()
                .any(|h| h.contains("--starts lhs")),
            "the bound-pinned-start remedy still has to name a drawing rule");
    }

    /// The threshold in a `RhatHigh` message was formatted `{:.1}`, so every
    /// value in the band camdl actually cares about rendered the same: 1.01,
    /// 1.05 and 1.1 all printed as "1.0". A reader could not tell which bar
    /// the finding was drawn against, and "1.0" is not a threshold anything
    /// applies. The message must also name which statistic — R̂ has been the
    /// rank-normalized split statistic of Vehtari et al. (2021) since gh#84,
    /// not the classic Gelman & Rubin one, and the two disagree by a third on
    /// a drifting-chain fit.
    #[test]
    fn the_rhat_finding_names_its_statistic_and_its_threshold_exactly() {
        let m = DiagnosticKind::RhatHigh {
            param: "beta".into(), rhat: 1.0295, threshold: 1.01,
        }.render();
        assert!(
            m.contains("1.01"),
            "the threshold applied must be legible, not rounded to 1.0: {m}"
        );
        assert!(
            !m.contains("threshold 1.0)") && !m.contains("threshold 1.0."),
            "and must not round a 1.01 bar to 1.0: {m}"
        );
        assert!(
            m.contains("rank-normalized"),
            "and must name which R̂ statistic it is: {m}"
        );
    }

    /// gh#631: the healthy band is kernel-specific. 0.83 acceptance is a
    /// well-tuned NUTS block (no error, in-band → this kind is not even
    /// constructed by the emitter; when constructed near the edges it warns)
    /// and simultaneously a broken random-walk chain (error).
    #[test]
    fn acceptance_severity_keys_on_kernel() {
        let nuts_ok = unhealthy(0.83, None, AcceptanceKernel::Nuts);
        assert_eq!(nuts_ok.severity(), Severity::Warning,
            "0.83 under NUTS is at worst a warning, never an error");
        let rw_bad = unhealthy(0.83, None, AcceptanceKernel::RandomWalk);
        assert_eq!(rw_bad.severity(), Severity::Error,
            "0.83 under random-walk MH is the >0.80 error band");
        let nuts_collapsed = unhealthy(0.004, None, AcceptanceKernel::Nuts);
        assert_eq!(nuts_collapsed.severity(), Severity::Error,
            "0.4% under NUTS is the genuinely-stuck error band");
    }

    #[test]
    fn acceptance_message_names_the_kernel_band() {
        let m = unhealthy(0.83, Some("r_eff".into()), AcceptanceKernel::Nuts).render();
        assert!(m.contains("[60%, 95%]") && m.contains("NUTS"),
            "NUTS message names its own band: {m}");
        let m = unhealthy(0.83, None, AcceptanceKernel::RandomWalk).render();
        assert!(m.contains("[15%, 50%]"), "RW message keeps its band: {m}");
    }

    /// gh#299 item 3. The band a user is told about and the band the emitter
    /// applies must be the same band. They were not: the message read
    /// `[15%, 50%]` while both emitters compared against 0.10, so a random-walk
    /// chain accepting 12% was silently in-band while being told, if it ever
    /// tripped, that 15% was the floor.
    #[test]
    fn the_published_band_is_the_band_that_fires() {
        for kernel in [AcceptanceKernel::RandomWalk, AcceptanceKernel::Nuts] {
            let (lo, hi) = kernel.healthy_band();
            let msg = unhealthy(lo - 0.01, None, kernel).render();
            assert!(msg.contains(&format!("[{:.0}%, {:.0}%]", lo * 100.0, hi * 100.0)),
                "{kernel:?}: message must name the band that fires: {msg}");
            // Just inside both ends: silent. Just outside: reported.
            assert!(acceptance_diagnostic(None, lo, None, kernel).is_none(),
                "{kernel:?}: the lower edge is healthy");
            assert!(acceptance_diagnostic(None, hi, None, kernel).is_none(),
                "{kernel:?}: the upper edge is healthy");
            assert!(acceptance_diagnostic(None, lo - 1e-6, None, kernel).is_some(),
                "{kernel:?}: below the lower edge must be reported");
            assert!(acceptance_diagnostic(None, hi + 1e-6, None, kernel).is_some(),
                "{kernel:?}: above the upper edge must be reported");
        }
        assert_eq!(AcceptanceKernel::RandomWalk.healthy_band(), (0.15, 0.50),
            "the random-walk band camdl publishes starts at 15%, not 10%");
    }

    /// The band an emitted finding carries is the band that fired it, as
    /// fractions a reader keys on, and the message names the same numbers:
    /// the structured fields and the sentence cannot disagree.
    #[test]
    fn an_unhealthy_rate_carries_the_band_it_fell_outside() {
        for kernel in [AcceptanceKernel::RandomWalk, AcceptanceKernel::Nuts] {
            let (lo, hi) = kernel.healthy_band();
            let d = acceptance_diagnostic(Some(2), lo / 2.0, None, kernel).expect("below the band");
            let DiagnosticKind::AcceptanceRateUnhealthy { band_lo, band_hi, .. } = &d else {
                panic!("{d:?}")
            };
            assert_eq!((*band_lo, *band_hi), (Some(lo), Some(hi)), "{kernel:?}");
            assert_eq!(kernel.band(), AcceptanceBand { kernel, band_lo: lo, band_hi: hi });
            let json = serde_json::to_value(&d).unwrap();
            assert_eq!((json["band_lo"].as_f64(), json["band_hi"].as_f64()), (Some(lo), Some(hi)));
            assert!(d.render().contains(&format!("[{:.0}%, {:.0}%]", lo * 100.0, hi * 100.0)),
                "{}", d.render());
        }
    }

    /// An `acceptance_rate_unhealthy` entry written before the band was
    /// recorded is read, not refused: its band is `None`, nothing is guessed
    /// for it, and it prints as the message it stored, alone, with its chain
    /// in front.
    #[test]
    fn an_acceptance_entry_without_a_recorded_band_reads_and_prints_as_stored() {
        let stored = "chain acceptance rate 2.0% is outside healthy range [15%, 50%] (random-walk MH).";
        let old: Diagnostic = serde_json::from_value(serde_json::json!({
            "kind": { "type": "acceptance_rate_unhealthy", "rate": 0.02, "param": null,
                      "kernel": "random_walk", "chain_id": 3 },
            "severity": "warning", "message": stored, "method": "pmmh",
            "timestamp": "2026-10-20T00:00:00Z",
        })).expect("an entry without its band reads");
        let DiagnosticKind::AcceptanceRateUnhealthy { band_lo, band_hi, .. } = &old.kind else { panic!() };
        assert_eq!((*band_lo, *band_hi), (None, None), "no band is guessed");
        assert!(!old.kind.rerenders());
        assert_eq!(old.kind.merge_key(), MergeKey::Never, "it prints alone");
        assert_eq!(render_findings_entry(&[&old]), format!("chain 3: {stored}"));
        assert!(old.kind.render().contains("(band not recorded)"), "{}", old.kind.render());
        let back = serde_json::to_value(&old.kind).unwrap();
        assert!(back.get("band_lo").is_none(), "written back as recorded: {back}");
        // A new entry still prints from its fields.
        let new = acceptance_diagnostic(Some(3), 0.02, None, AcceptanceKernel::RandomWalk).unwrap();
        let d = Diagnostic { kind: new, severity: Severity::Warning, message: "ignored".into(),
            method: "pmmh".into() };
        assert!(render_findings_entry(&[&d]).contains("[15%, 50%]"));
    }

    /// The gh#299 item 3 regression proper: NUTS runs at 0.90-0.99 and targets
    /// ~0.8. Under the random-walk band every one of those is a finding —
    /// which is what buried the genuinely fatal 0.4%-stuck chain of gh#607 in
    /// forty identical-looking entries per run.
    #[test]
    fn a_well_tuned_nuts_block_draws_no_finding_but_a_random_walk_one_would() {
        for rate in [0.80, 0.87, 0.92, 0.95] {
            assert!(
                acceptance_diagnostic(None, rate, None, AcceptanceKernel::Nuts).is_none(),
                "{rate} is a healthy NUTS block and must not be reported"
            );
            assert!(
                acceptance_diagnostic(None, rate, None, AcceptanceKernel::RandomWalk).is_some(),
                "fixture premise: {rate} IS outside the random-walk band"
            );
        }
        // A collapsed NUTS kernel still lands, and still as an error.
        let stuck = acceptance_diagnostic(None, 0.004, None, AcceptanceKernel::Nuts)
            .expect("0.4% under NUTS is a finding");
        assert_eq!(stuck.severity(), Severity::Error);
    }

    /// gh#901: an entry in `diagnostics.json` names the method that emitted
    /// it, under `method`.
    ///
    /// The field held the string every collector is constructed with — the
    /// method's own name (`"pgas"`, `"nuts"`, `Algorithm::method_name()`) —
    /// but spelled it `stage`, a word the store levels, the fit config and the
    /// CLI all left with the `[stages]` -> `[method]` split. Two-sided on the
    /// serialized form, since that is what a reader of the file sees.
    #[test]
    fn a_serialized_diagnostic_names_its_method_and_never_a_stage() {
        let c = DiagnosticCollector::new("pgas");
        c.push(bad_init("beta", 0.3));
        let json = serde_json::to_string(&c.drain()).expect("diagnostics serialize");
        assert!(json.contains(r#""method":"pgas""#),
            "the entry must name its method under `method`:\n{json}");
        assert!(!json.contains(r#""stage""#),
            "and must not carry the old `stage` key:\n{json}");
    }

    /// One of every variant, with `x` in every `f64` slot it carries — nested
    /// ones included, since a `bad_init` record's `attempts` are what a reader
    /// of a refused chain consults, and a non-finite number there made the
    /// record unreadable the same way.
    fn every_variant(x: f64) -> Vec<DiagnosticKind> {
        use crate::inference::obs_attempt::{NegInfCause, ObsCellState, StreamAttempt};
        let attempt = StreamAttempt {
            stream: "cases".into(),
            time: x,
            date: None,
            cell: ObsCellState::Scored { y_obs: x },
            projected_max: Some(x),
            projected_median: Some(x),
            n_projected_zero: 0,
            n_projected_nan: 0,
            n_neg_inf: 2,
            neg_inf_causes: vec![
                (NegInfCause::ArgumentOutOfDomain { arg: "dispersion".into(), value: x }, 1),
                (NegInfCause::ObservedOutsideSupport { observed: x }, 1),
            ],
            n_live: 2,
            n_dead: 0,
            n_particles: 2,
        };
        vec![
            DiagnosticKind::RhatHigh { param: "beta".into(), rhat: x, threshold: x },
            DiagnosticKind::MultimodalLikelihood { ll_spread: x, max_chain_agreement: x },
            DiagnosticKind::ConvergenceIncomplete {
                max_chain_agreement: x, n_unconverged: 1, n_total: 2,
            },
            DiagnosticKind::LowESS { obs_time: x, ess: x, n_particles: 10, ess_fraction: x },
            DiagnosticKind::LowESSAtMLE { ess_mean: x, ess_min: x, n_particles: 10 },
            DiagnosticKind::InitialLoglikInfinite,
            DiagnosticKind::PerturbedSwarmInfeasible {
                start_loglik: x, steps: vec!["beta=0.200".into()],
            },
            DiagnosticKind::BadInit {
                chain_id: 3,
                params: std::collections::BTreeMap::from([("beta".to_string(), x)]),
                reason: "every particle scored -inf".into(),
                attempts: vec![attempt],
            },
            DiagnosticKind::MaxTreeDepthHits { n_hits: 1, n_sweeps: 2, pct: x, max_depth: 10 },
            DiagnosticKind::DivergentTransitions { n_divergent: 1, n_sweeps: 2 },
            DiagnosticKind::DegenerateAncestorSampling { pct: x, n_degenerate: 1, n_substeps: 2 },
            DiagnosticKind::LowTrajectoryRenewal { renewal: x },
            DiagnosticKind::PathRenewalCoalesced {
                prefix: x, gradient: x, first_bin: x, last_bin: x, aggregate: x,
                n_bins: 10, n_prefix_bins: 5,
            },
            DiagnosticKind::FilterWeightCollapse { n_sweeps: 1, n_total_sweeps: 2, n_windows: 3 },
            DiagnosticKind::FilterStarved {
                n_starved: 1, n_obs: 2, n_particles: 10, starved_below: x,
                worst_time: x, worst_mean: x, worst_min: x,
            },
            DiagnosticKind::GammaDensityDisabled { reason: "r".into() },
            DiagnosticKind::AcceptanceRateUnhealthy {
                rate: x, param: None, kernel: AcceptanceKernel::RandomWalk, chain_id: None,
                band_lo: Some(x), band_hi: Some(x),
            },
            DiagnosticKind::ParamNearBound {
                param: "beta".into(), value: x, bound: x, bound_type: "upper".into(),
            },
            DiagnosticKind::ProfileCIUnbounded { param: "beta".into(), direction: "above".into() },
            DiagnosticKind::FlatProfile { param: "beta".into(), curvature: x },
            DiagnosticKind::AutoRwSd { param: "beta".into(), rw_sd: x },
            DiagnosticKind::CompressedLogitPosition { param: "beta".into(), z: x },
            DiagnosticKind::AutoRwSdNoConsensus { n_good: 1, n_total: 2 },
            DiagnosticKind::CoolingExhausted {
                exhausted_at_iter: 1, total_iters: 2, rw_fraction_at_exhaustion: x,
            },
            DiagnosticKind::ObsModelMismatch {
                obs_time: x, observed: x, predicted_mean: x, n_sigma: x,
            },
            DiagnosticKind::ZeroRateNonzeroFlow { transition: "infection".into(), flow: 3 },
            DiagnosticKind::ResumeConfigMismatch { expected: "a".into(), found: "b".into() },
            DiagnosticKind::ResumeParamMissing { param: "beta".into() },
            DiagnosticKind::ScaleAtFloor {
                chain_id: 1, steps_at_floor: 3, warmup_steps: 10, target_accept: x,
            },
            DiagnosticKind::ScaleFarFromOptimum { chain_id: 1, final_scale: x },
            DiagnosticKind::ChainFrozen {
                chain_id: 1, n_draws: 50, burn_in: 10, n_steps: 50,
                sampler: FrozenSampler::Nuts { step_size: Some(x), n_divergent: 49 },
            },
            DiagnosticKind::ChainLoglikDiffers {
                chain_id: 2, column: "obs_ll".into(), diff: x, z: x, cutoff: x,
            },
            DiagnosticKind::If2FilteringFailure {
                chain_id: 1, n_failures: 3, n_low_ess: 12,
                n_iters_affected: 2, n_iters_total: 10, min_ess: x,
            },
        ]
    }

    /// Position in declaration order. No wildcard arm, so a new variant does
    /// not compile until it is listed here — and the coverage assertion in
    /// the round-trip test then fails until `every_variant` builds it.
    fn variant_index(k: &DiagnosticKind) -> usize {
        use DiagnosticKind::*;
        match k {
            RhatHigh { .. } => 0,
            MultimodalLikelihood { .. } => 1,
            ConvergenceIncomplete { .. } => 2,
            LowESS { .. } => 3,
            LowESSAtMLE { .. } => 4,
            InitialLoglikInfinite => 5,
            BadInit { .. } => 6,
            MaxTreeDepthHits { .. } => 7,
            DivergentTransitions { .. } => 8,
            DegenerateAncestorSampling { .. } => 9,
            LowTrajectoryRenewal { .. } => 10,
            PathRenewalCoalesced { .. } => 11,
            FilterWeightCollapse { .. } => 12,
            FilterStarved { .. } => 13,
            GammaDensityDisabled { .. } => 14,
            AcceptanceRateUnhealthy { .. } => 15,
            ParamNearBound { .. } => 16,
            ProfileCIUnbounded { .. } => 17,
            FlatProfile { .. } => 18,
            AutoRwSd { .. } => 19,
            CompressedLogitPosition { .. } => 20,
            AutoRwSdNoConsensus { .. } => 21,
            CoolingExhausted { .. } => 22,
            ObsModelMismatch { .. } => 23,
            ZeroRateNonzeroFlow { .. } => 24,
            ResumeConfigMismatch { .. } => 25,
            ResumeParamMissing { .. } => 26,
            PerturbedSwarmInfeasible { .. } => 27,
            ScaleAtFloor { .. } => 28,
            ScaleFarFromOptimum { .. } => 29,
            ChainFrozen { .. } => 30,
            ChainLoglikDiffers { .. } => 31,
            If2FilteringFailure { .. } => 32,
        }
    }

    /// One formatter for every per-chain rate: one decimal from 1%, two
    /// significant digits below it — the proposal's three examples, and the
    /// rates of the beta tutorial's two stuck chains.
    #[test]
    fn fmt_rate_reads_small_rates_at_two_significant_digits() {
        assert_eq!(fmt_rate(0.396), "39.6%");
        assert_eq!(fmt_rate(0.001), "0.10%");
        assert_eq!(fmt_rate(0.0005), "0.050%");
        assert_eq!(fmt_rate(0.0), "0.0%");
        assert_eq!(fmt_rate(0.105), "10.5%");
        assert_eq!(fmt_rate(0.0123), "1.2%");
    }

    fn acc(chain: usize, rate: f64) -> DiagnosticKind {
        acceptance_diagnostic(Some(chain), rate, None, AcceptanceKernel::RandomWalk).unwrap()
    }

    /// Two chains' acceptance findings with the same side, kernel, band and
    /// severity share a key; the rate is never part of it. A pooled rate (no
    /// chain) and a different severity do not merge.
    #[test]
    fn findings_merge_only_on_an_equal_key() {
        assert_eq!(acc(0, 0.0005).merge_key(), acc(1, 0.001).merge_key());
        assert!(matches!(acc(0, 0.0005).merge_key(), MergeKey::Group { .. }));
        assert_ne!(acc(0, 0.001).merge_key(), acc(1, 0.12).merge_key(),
            "an error-level and a warning-level rate keep their own icons");
        assert_ne!(acc(0, 0.01).merge_key(), acc(1, 0.9).merge_key(), "below is not above");
        let pooled = acceptance_diagnostic(None, 0.01, None, AcceptanceKernel::RandomWalk).unwrap();
        assert_eq!(pooled.merge_key(), MergeKey::Never);
        let bad = DiagnosticKind::BadInit {
            chain_id: 0, params: Default::default(), reason: "r".into(), attempts: vec![],
        };
        assert_eq!(bad.merge_key(), MergeKey::Never);
        assert_eq!(bad.chain(), Some(0));
        let floor = |c, n| DiagnosticKind::ScaleAtFloor {
            chain_id: c, steps_at_floor: n, warmup_steps: 1000, target_accept: 0.337,
        };
        assert_eq!(floor(0, 241).merge_key(), floor(1, 365).merge_key());
    }

    /// The merged entries read as the proposal prints them; one chain prints
    /// its one-chain sentence behind its chain id.
    #[test]
    fn a_merged_entry_names_every_chain_and_each_value() {
        let (a, b) = (acc(0, 0.0005), acc(1, 0.001));
        assert_eq!(render_entry(&[&a, &b]),
            "chains 0, 1: chain acceptance rates 0.050% and 0.10% are outside healthy \
             range [15%, 50%] (random-walk MH).");
        assert_eq!(render_entry(&[&a]),
            "chain 0: chain acceptance rate 0.050% is outside healthy range [15%, 50%] (random-walk MH).");
        let floor = |c, n| DiagnosticKind::ScaleAtFloor {
            chain_id: c, steps_at_floor: n, warmup_steps: 1000, target_accept: 0.337,
        };
        let (f0, f1) = (floor(0, 241), floor(1, 365));
        let merged = render_entry(&[&f0, &f1]);
        let lines: Vec<&str> = merged.lines().collect();
        assert_eq!(lines[0], "chains 0, 1: the adaptive proposal scale sat at its lower bound (lambda = 4.5e-5)");
        assert_eq!(lines[1], "for 241 and 365 of 1000 warm-up steps: no scale reached the");
        assert_eq!(lines[2], "33.7% target acceptance, so the proposal is far narrower");
        assert_eq!(lines.len(), 8);
        assert_eq!(render_entry(&[&f0]).lines().nth(1), Some("for 241 of 1000 warm-up steps: no scale reached the"));
    }

    /// gh#1032. A frozen chain's finding says what was observed — the chain,
    /// its draws all one vector — and then what the sampler recorded: under
    /// NUTS how many post-burn-in steps diverged, at which step size, after
    /// how long a warm-up; under random-walk MH that no proposal was accepted.
    /// "Every step diverged" is claimed only when every step did.
    #[test]
    fn a_frozen_chain_says_what_it_did_and_what_its_sampler_recorded() {
        let nuts = |n_divergent| DiagnosticKind::ChainFrozen {
            chain_id: 1, n_draws: 50, burn_in: 10, n_steps: 50,
            sampler: FrozenSampler::Nuts { step_size: Some(0.4998), n_divergent },
        };
        let all = render_entry(&[&nuts(50)]);
        assert!(all.starts_with("chain 1: took no step after burn-in: all 50 retained draws \
            are one parameter vector"), "{all}");
        assert!(all.contains("Every one of its 50 post-burn-in NUTS steps diverged, at the \
            step size 0.4998 that adaptation ended on after burn_in = 10 sweeps"), "{all}");
        let some = nuts(36).render();
        assert!(some.contains("36 of its 50 post-burn-in NUTS steps diverged and none of the \
            others moved θ"), "{some}");
        assert!(!some.contains("Every one"), "{some}");
        let rw = DiagnosticKind::ChainFrozen {
            chain_id: 0, n_draws: 200, burn_in: 100, n_steps: 200,
            sampler: FrozenSampler::RandomWalk,
        };
        assert!(rw.render().contains("None of its 200 post-burn-in proposals was accepted \
            (burn_in = 100)."), "{}", rw.render());
        for k in [nuts(50), rw] {
            assert_eq!(k.severity(), Severity::Error);
            assert_eq!(k.merge_key(), MergeKey::Never, "each chain's numbers are its own");
            assert!(!k.hints(HintContext::default()).is_empty());
        }
    }

    /// The compressed-position warning states the direction a step fixed in z
    /// has near an end of the box: it moves θ less there than at the midpoint.
    #[test]
    fn the_compressed_position_warning_says_a_step_moves_theta_less() {
        let r = DiagnosticKind::CompressedLogitPosition { param: "gamma".into(), z: -3.0 }.render();
        assert!(r.contains("|z| = 3.0") && r.contains("moves it about 6× less"), "{r}");
        assert!(!r.contains("rw_sd") && !r.contains("logit position"), "{r}");
    }

    /// A near-bound report shows a small estimate, not `0.0000` (a box
    /// [0, 1e-3] reports one below 1e-5), and names the methods that can
    /// place an estimate on the bound.
    #[test]
    fn a_small_near_bound_value_is_shown() {
        let d = DiagnosticKind::ParamNearBound {
            param: "c".into(), value: 3.2e-6, bound: 0.0, bound_type: "lower".into(),
        };
        let r = d.render();
        assert!(r.contains("'c' = 3.2000e-6") && r.contains("bound 0.0000"), "{r}");
        assert!(r.contains("profile 'c', or refit with nl-sbplx (ODE backend only)"), "{r}");
        assert!(!r.contains("bobyqa"), "{r}");
    }

    /// A rank-normalized R̂ is `+∞` when every chain sat at its own single
    /// value — a sampler that never accepted a move, from spread starts — and
    /// that is exactly when the `RhatHigh` finding matters most. `serde_json`
    /// writes a non-finite `f64` as `null` and refuses `null` for an `f64` on
    /// the way back, so the finding made the whole `diagnostics.json`
    /// unreadable, and `fit summary` dropped every record in it, the refused
    /// chains' `bad_init` records included.
    #[test]
    fn an_infinite_rhat_reads_back_from_diagnostics_json_beside_a_refused_chain() {
        // The R̂ the runner would hand the finding, from the estimator itself.
        let frozen = vec![vec![0.24; 30], vec![0.44; 30]];
        let rhat = crate::inference::convergence::rank_convergence(&frozen)
            .expect("frozen chains are scored")
            .rhat;
        assert_eq!(rhat, f64::INFINITY,
            "fixture premise: two frozen chains at different values give R̂ = +inf");

        let c = DiagnosticCollector::new("pmmh");
        c.push(DiagnosticKind::RhatHigh { param: "beta".into(), rhat, threshold: 1.1 });
        c.push(bad_init("beta", 4.8));
        let path = std::env::temp_dir().join(format!(
            "camdl_diag_inf_rhat_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos(),
        ));
        c.write_json(path.to_str().unwrap()).expect("diagnostics.json is written");
        let raw = std::fs::read_to_string(&path).expect("written file reads");
        let _ = std::fs::remove_file(&path);

        let back: Vec<Diagnostic> = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("diagnostics.json must read back: {e}\n{raw}"));
        assert_eq!(back.len(), 2, "both records survive:\n{raw}");
        match &back[0].kind {
            DiagnosticKind::RhatHigh { rhat, .. } => assert_eq!(*rhat, f64::INFINITY,
                "the infinity itself survives, not a stand-in:\n{raw}"),
            other => panic!("first record is the R̂ finding, got {other:?}"),
        }
        assert_eq!(back[0].severity, Severity::Error, "and still reads as an error");
        assert!(matches!(back[1].kind, DiagnosticKind::BadInit { chain_id: 1, .. }),
            "the refused chain's record is read:\n{raw}");
    }

    /// Every variant, with every `f64` it carries at `+∞`, `−∞` and `NaN`,
    /// writes and reads back to the same bytes. `NaN` is not `PartialEq` with
    /// itself, so equality is checked on the re-serialized text, which also
    /// keeps `+∞`, `−∞` and `NaN` apart.
    #[test]
    fn every_variant_round_trips_non_finite_numbers_losslessly() {
        let covered: std::collections::BTreeSet<usize> =
            every_variant(0.5).iter().map(variant_index).collect();
        assert_eq!(covered, (0..33).collect(),
            "every_variant must build one of every DiagnosticKind variant");

        for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for kind in every_variant(x) {
                let first = serde_json::to_string(&kind).expect("serializes");
                let back: DiagnosticKind = serde_json::from_str(&first)
                    .unwrap_or_else(|e| panic!("{x} must read back: {e}\n{first}"));
                let second = serde_json::to_string(&back).expect("re-serializes");
                assert_eq!(first, second, "the round trip at {x} must be lossless");
            }
        }
    }

    /// A finite number is written as the JSON number it always was: the
    /// non-finite representation must not move a single byte of an ordinary
    /// file, which existing readers (`fit summary`, the end-to-end tests, the
    /// watcher) parse. Pinned on the bytes the writer produced before the
    /// non-finite fix.
    #[test]
    fn finite_numbers_keep_their_on_disk_bytes() {
        let json: Vec<String> = every_variant(0.25).iter()
            .map(|k| serde_json::to_string(k).expect("serializes"))
            .collect();
        let want = [
            r#"{"type":"rhat_high","param":"beta","rhat":0.25,"threshold":0.25}"#,
            r#"{"type":"multimodal_likelihood","ll_spread":0.25,"max_chain_agreement":0.25}"#,
            r#"{"type":"convergence_incomplete","max_chain_agreement":0.25,"n_unconverged":1,"n_total":2}"#,
            r#"{"type":"low_e_s_s","obs_time":0.25,"ess":0.25,"n_particles":10,"ess_fraction":0.25}"#,
            r#"{"type":"low_e_s_s_at_m_l_e","ess_mean":0.25,"ess_min":0.25,"n_particles":10}"#,
            r#"{"type":"initial_loglik_infinite"}"#,
            r#"{"type":"perturbed_swarm_infeasible","start_loglik":0.25,"steps":["beta=0.200"]}"#,
            concat!(
                r#"{"type":"bad_init","chain_id":3,"params":{"beta":0.25},"#,
                r#""reason":"every particle scored -inf","attempts":[{"stream":"cases","#,
                r#""time":0.25,"date":null,"cell":{"state":"scored","y_obs":0.25},"#,
                r#""projected_max":0.25,"projected_median":0.25,"n_projected_zero":0,"#,
                r#""n_projected_nan":0,"n_neg_inf":2,"neg_inf_causes":[[{"cause":"#,
                r#""argument_out_of_domain","arg":"dispersion","value":0.25},1],"#,
                r#"[{"cause":"observed_outside_support","observed":0.25},1]],"#,
                r#""n_live":2,"n_dead":0,"n_particles":2}]}"#,
            ),
            r#"{"type":"max_tree_depth_hits","n_hits":1,"n_sweeps":2,"pct":0.25,"max_depth":10}"#,
            r#"{"type":"divergent_transitions","n_divergent":1,"n_sweeps":2}"#,
            r#"{"type":"degenerate_ancestor_sampling","pct":0.25,"n_degenerate":1,"n_substeps":2}"#,
            r#"{"type":"low_trajectory_renewal","renewal":0.25}"#,
            concat!(
                r#"{"type":"path_renewal_coalesced","prefix":0.25,"gradient":0.25,"#,
                r#""first_bin":0.25,"last_bin":0.25,"aggregate":0.25,"n_bins":10,"#,
                r#""n_prefix_bins":5}"#,
            ),
            r#"{"type":"filter_weight_collapse","n_sweeps":1,"n_total_sweeps":2,"n_windows":3}"#,
            concat!(
                r#"{"type":"filter_starved","n_starved":1,"n_obs":2,"n_particles":10,"#,
                r#""starved_below":0.25,"worst_time":0.25,"worst_mean":0.25,"worst_min":0.25}"#,
            ),
            r#"{"type":"gamma_density_disabled","reason":"r"}"#,
            concat!(
                r#"{"type":"acceptance_rate_unhealthy","rate":0.25,"param":null,"#,
                r#""kernel":"random_walk","chain_id":null,"band_lo":0.25,"band_hi":0.25}"#,
            ),
            r#"{"type":"param_near_bound","param":"beta","value":0.25,"bound":0.25,"bound_type":"upper"}"#,
            r#"{"type":"profile_c_i_unbounded","param":"beta","direction":"above"}"#,
            r#"{"type":"flat_profile","param":"beta","curvature":0.25}"#,
            r#"{"type":"auto_rw_sd","param":"beta","rw_sd":0.25}"#,
            r#"{"type":"compressed_logit_position","param":"beta","z":0.25}"#,
            r#"{"type":"auto_rw_sd_no_consensus","n_good":1,"n_total":2}"#,
            concat!(
                r#"{"type":"cooling_exhausted","exhausted_at_iter":1,"total_iters":2,"#,
                r#""rw_fraction_at_exhaustion":0.25}"#,
            ),
            concat!(
                r#"{"type":"obs_model_mismatch","obs_time":0.25,"observed":0.25,"#,
                r#""predicted_mean":0.25,"n_sigma":0.25}"#,
            ),
            r#"{"type":"zero_rate_nonzero_flow","transition":"infection","flow":3}"#,
            r#"{"type":"resume_config_mismatch","expected":"a","found":"b"}"#,
            r#"{"type":"resume_param_missing","param":"beta"}"#,
            concat!(
                r#"{"type":"scale_at_floor","chain_id":1,"steps_at_floor":3,"#,
                r#""warmup_steps":10,"target_accept":0.25}"#,
            ),
            r#"{"type":"scale_far_from_optimum","chain_id":1,"final_scale":0.25}"#,
            concat!(
                r#"{"type":"chain_frozen","chain_id":1,"n_draws":50,"burn_in":10,"n_steps":50,"#,
                r#""sampler":{"kernel":"nuts","step_size":0.25,"n_divergent":49}}"#,
            ),
            concat!(
                r#"{"type":"chain_loglik_differs","chain_id":2,"column":"obs_ll","#,
                r#""diff":0.25,"z":0.25,"cutoff":0.25}"#,
            ),
            concat!(
                r#"{"type":"if2_filtering_failure","chain_id":1,"n_failures":3,"#,
                r#""n_low_ess":12,"n_iters_affected":2,"n_iters_total":10,"min_ess":0.25}"#,
            ),
        ];
        assert_eq!(json.len(), want.len());
        for (got, want) in json.iter().zip(want) {
            assert_eq!(got, want, "a finite number's on-disk form must not change");
        }
    }
}
