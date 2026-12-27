//! Particle Gibbs with Ancestor Sampling (PGAS) — Bayesian posterior
//! sampling via Gibbs sweeps alternating θ|X (exact MH) and X|θ,y
//! (conditional SMC with ancestor sampling).
//!
//! Lindsten, Jordan & Schön (2014). "Particle Gibbs with ancestor
//! sampling." JMLR 15:2145–2184.
//!
//! PGAS avoids the particle filter variance problem that plagues PMMH:
//! with the full trajectory X known, the complete-data log-likelihood
//! is exact (no estimation noise). The latent trajectory is refreshed
//! via CSMC-AS, which conditions on a reference trajectory and uses
//! ancestor sampling to maintain diversity.

use serde::{Serialize, Deserialize};
use rayon::prelude::*;

use crate::chain_binomial::{StepScratch, step_one, RATE_EPSILON};
use crate::compiled_model::CompiledModel;
use crate::rng::StatefulRng;
use crate::error::{InitSource, SimError};
use crate::inference::obs_loglik::{poisson_logpmf, binom_logpmf};
use crate::inference::numerics::BINOM_PROB_EPS;
use crate::inference::particle_filter::Observation;
use crate::inference::resampling::{conditional_multinomial_resample, log_weights_all_equal};
use crate::inference::pmmh::Prior;
use crate::inference::types::{EstimatedParam, RESAMPLE_RNG_STREAM, init_particle_rngs, restore_z_values};

/// Process-noise variance floor below which an overdispersed transition is
/// treated as carrying no gamma multiplier. Must match between the PGAS
/// log-density (`density`) and its gradient (`pgas_grad`): a divergence
/// desyncs the value path's gamma index from the gradient's, corrupting the
/// trajectory's energy.
pub(crate) const OVERDISP_SIGMA_SQ_FLOOR: f64 = 1e-30;
use crate::propensity::{eval_propensities, EvalCtx};
use crate::resolved_expr::eval_resolved;
use crate::schedule::{Cursor, Schedule, StepPolicy};
use crate::state::{IntState, RealState};


// ═══════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════

/// PGAS configuration.
pub struct PGASConfig {
    /// Which binomial sampler the chain-binomial draws use. Selecting `Btrs`
    /// changes the draws, so it arrives from `Algorithm::PGAS.binomial`, a typed
    /// field that enters the run address, and not from an environment variable.
    pub binomial: crate::rng::BinomialAlgorithm,
    pub n_particles: usize,
    pub n_sweeps: usize,
    pub burn_in: usize,
    pub thin: usize,
    pub dt: f64,
    /// Use NUTS (gradient-based) for the θ|X step instead of MH-within-Gibbs.
    /// Requires rate_grad expressions in the IR (compiled with autodiff).
    /// Falls back to MH if gradients are not available.
    pub use_nuts: bool,
    /// Use dense (full covariance) mass matrix for NUTS. Default: true.
    /// Dense handles parameter correlations (e.g., R0-amplitude ridge).
    /// Set false for diagonal-only (handles scale but not correlations).
    pub dense_mass: bool,
    /// Maximum NUTS tree depth. Default: 10.
    pub max_tree_depth: usize,
    /// Number of CSMC-only sweeps before parameter updates begin.
    /// During warm-up, the trajectory is refreshed via CSMC-AS but
    /// parameters are held fixed. Default: 0 (no warm-up).
    pub trajectory_warmup: usize,
    /// Number of CSMC trajectory updates per parameter update.
    /// Default: 1. Higher values (e.g., 3-5) improve trajectory
    /// convergence on models with long time series where ancestor
    /// sampling is the bottleneck. Each extra CSMC sweep renovates
    /// more of the trajectory before the next NUTS step.
    pub csmc_sweeps_per_nuts: usize,
    /// Observation-time alignment for the substep grid.
    /// `Snap` (default): the uniform `dt` grid, each observation scored on the
    /// grid time nearest it. `Exact`: tile each observation window with
    /// full-`dt` steps plus a shortened remainder landing exactly on the obs
    /// time (`build_substep_grid`). The CLI runs `Snap`, and refuses data
    /// whose period boundaries lie off the grid, so nothing is moved.
    pub step_policy: StepPolicy,
    /// Run the ancestor-sampling move (default `true`). `false` is plain
    /// particle Gibbs without AS — a valid kernel in its own right (ADH 2010;
    /// AS is the LJS mixing addition) used as a diagnostic control: it
    /// measures what AS contributes to renewal, and what it costs. Spelled
    /// `ancestor_sampling = false` in the `[method]` table or
    /// `--no-ancestor-sampling` on the CLI; identity-bearing (it changes the
    /// sampled draws), riding the method payload like `binomial` does.
    pub ancestor_sampling: bool,
}

impl super::traits::InferenceConfig for PGASConfig {
    fn n_particles(&self) -> usize { self.n_particles }
    fn dt(&self) -> f64 { self.dt }
}

/// Per-substep record: minimal information for transition density
/// evaluation and trajectory reconstruction.
#[derive(Clone, Serialize, Deserialize)]
pub struct SubstepRecord {
    /// Compartment counts before this substep — the exact snapshot that
    /// step_one evaluated propensities from. The density must use this
    /// (not the previous substep's post-clamp counts) to avoid the
    /// clamping mismatch where n_exit > n_src_clamped.
    pub counts_before: Vec<i64>,
    /// Compartment counts after this substep (post-clamp, post-intervention).
    /// Used as input to the next substep's step_one.
    pub counts_after: Vec<i64>,
    /// Per-transition flow counts for this substep only.
    pub flows: Vec<u64>,
    /// Gamma multipliers used at this substep (one per overdispersed
    /// source group, in source_groups order). Empty if no overdispersion.
    pub gammas: Vec<f64>,
    /// Realized start-time of this substep — the time `step_one` froze
    /// propensities at. Every density consumer reads its time argument from
    /// here instead of recomputing `t_start + s*dt`. Under `snap` alignment it
    /// equals `t_start + s*dt`; under `exact` it is the window-tiled realized
    /// time.
    pub t0: f64,
    /// Realized duration of this substep — the magnitude that enters every
    /// density/gradient term (`p = 1 - exp(-rate*dt_substep)`,
    /// `shape = dt_substep/σ²`, …). Under `snap` it equals the run `dt`;
    /// under `exact` it is the (possibly shortened) tiled step.
    pub dt_substep: f64,
}

/// Full trajectory stored at substep resolution.
#[derive(Clone, Serialize, Deserialize)]
pub struct PGASTrajectory {
    /// Compartment counts at simulation start (before any substep).
    pub initial_counts: Vec<i64>,
    /// One record per substep, ordered chronologically.
    pub substeps: Vec<SubstepRecord>,
}

impl PGASTrajectory {
    /// A directionally-coherent per-substep state path: the compartment counts
    /// at the end of each substep, reconstructed so the path is a single
    /// continuous lineage.
    ///
    /// **What this defends against.** A `SubstepRecord` sequence in which
    /// `counts_after[s] != counts_before[s+1]` — the raw `counts_after` sequence
    /// jumps (apparent backflow — e.g. `S` *increasing* in an SEIRD), and the
    /// jump compounds as a fixed offset over the suffix. A CSMC-AS traceback
    /// produces that at an ancestor-sampling join if the reference slot records
    /// its own pre-state rather than the pre-state of the ancestor it has been
    /// assigned. `csmc_as` re-anchors the reference slot on its sampled
    /// ancestor, so it returns a continuous path and this method is an identity
    /// on it (pinned by `tests/csmc_splice_continuity.rs`). The method guards
    /// against a corrupt record from any other producer, and carries the
    /// negative-count check.
    ///
    /// **Why the net delta is the fix.** The per-substep net delta
    /// `counts_after[s] - counts_before[s]` is exactly the realized state change
    /// at substep `s` (it already includes events/balance/clamping, whatever
    /// `step_one` did). At a join the reference suffix is offset by a constant
    /// `Δ` in both `counts_before` and `counts_after`, so `Δ` **cancels** in the
    /// difference. Chaining these deltas from the first substep's pre-state
    /// therefore yields a path that is continuous, conserves whatever the
    /// per-substep transitions conserve, and is directionally valid by
    /// construction — without needing the model stoichiometry here.
    ///
    /// On a coherent (join-free) trajectory this reproduces `counts_after`
    /// exactly. Returns one state vector per substep. `Err` only on a corrupt
    /// record (mismatched compartment vector lengths).
    pub fn coherent_counts_after(&self) -> Result<Vec<Vec<i64>>, String> {
        let mut out = Vec::with_capacity(self.substeps.len());
        let Some(first) = self.substeps.first() else { return Ok(out) };
        let n_comp = first.counts_before.len();
        let mut state = first.counts_before.clone();
        for (s, rec) in self.substeps.iter().enumerate() {
            if rec.counts_before.len() != n_comp || rec.counts_after.len() != n_comp {
                return Err(format!(
                    "PGASTrajectory::coherent_counts_after: substep {s} has \
                     {}/{} compartment counts, expected {n_comp}",
                    rec.counts_before.len(), rec.counts_after.len()));
            }
            for i in 0..n_comp {
                state[i] += rec.counts_after[i] - rec.counts_before[i];
                // Directionality guard: a coherent compartment count cannot go
                // negative. If chaining the realized deltas produces one,
                // the record is corrupt — surface it (the writer logs + skips the
                // file) rather than emitting a physically-impossible trajectory.
                if state[i] < 0 {
                    return Err(format!(
                        "PGASTrajectory::coherent_counts_after: compartment {i} went \
                         negative ({}) at substep {s} — incoherent trajectory record",
                        state[i]));
                }
            }
            out.push(state.clone());
        }
        Ok(out)
    }

    /// Project this substep-resolution reference path into the shared
    /// [`crate::state::Trajectory`] output type — the same type `simulate`
    /// produces — plus a per-substep, per-incidence-stream `inc_<stream>`
    /// matrix (`incidence[s][k]`), so one posterior-trajectory writer serves
    /// `simulate` and PGAS alike.
    ///
    /// **Counts.** Each snapshot's integer state is the directionally-coherent
    /// path from [`coherent_counts_after`](Self::coherent_counts_after) (the
    /// net-delta-chained counts, not the raw per-substep `counts_after` — see
    /// that method for why the CSMC-AS join can leave the raw sequence
    /// incoherent). The density internals (`counts_before`, `gammas`,
    /// `dt_substep` as a stored field) are dropped: an output trajectory carries
    /// state + flows, not the likelihood machinery.
    ///
    /// **Time.** The first snapshot is the initial-condition row at `t_start`
    /// (`substeps[0].t0`, the path's anchor state `substeps[0].counts_before`,
    /// zeroed flows); each subsequent snapshot is stamped at the substep's
    /// realized END time `t0 + dt_substep` — read from the record, never
    /// recomputed as `t_start + s·dt`, so an off-grid / exact tiling can't
    /// misstamp. Emitting the `t_start` row is what makes the aggregate
    /// `Σ flow_infection == S₀ − S_final` hold in a seeded stratum: the
    /// first substep's flow gets its S decrement recorded against the true `S₀`,
    /// not a post-first-substep value.
    ///
    /// **Flows.** The per-substep integer flows ride through as [`Flows::Int`];
    /// the prepended `t_start` row carries zeroed flows (no interval precedes it).
    ///
    /// **Incidence (`inc_<stream>`).** For each incidence stream (the
    /// `(name, flow_indices)` pairs from
    /// [`MultiStreamObsModel::incidence_streams`]), the column value at substep
    /// `s` is `Σ_{i ∈ flow_indices} flows[s][i]` — the model's declared
    /// `FlowSum` projection applied to that substep's flows. It never
    /// finite-differences compartment counts (`−ΔS`, `diff(flow)`), which is
    /// unsafe under event/balance interactions.
    /// `incidence` is empty (and the writer emits no `inc_*` columns) when the
    /// model has no incidence streams.
    pub fn to_trajectory(
        &self,
        incidence_streams: &[(String, Vec<usize>)],
    ) -> Result<(crate::state::Trajectory, Vec<Vec<f64>>), String> {
        use crate::state::{Flows, IntState, RealState, Snapshot, Trajectory};

        let coherent = self.coherent_counts_after()?;
        let mut traj = Trajectory::new();
        let mut incidence: Vec<Vec<f64>> = Vec::with_capacity(self.substeps.len() + 1);

        // Emit the initial-condition row at `t_start` first, so the saved path
        // carries its own starting point. Without it the first written row is
        // the END of substep 0, so that substep's infection flow has no S decrement
        // recorded before it — and the aggregate `Σ flow_infection == S₀ − S_final`
        // then fails by *exactly* `flow_infection[0]` in any stratum seeded with
        // `I₀ > 0` (the seed-stratum residual). The anchor is
        // `substeps[0].counts_before` — the same pre-state `coherent_counts_after`
        // chains its deltas from, so the path stays continuous — stamped at
        // `substeps[0].t0` (the realized `t_start`, read from the record, never
        // recomputed). Flows are zero: no interval precedes `t_start`. This mirrors
        // the forward chain-binomial writer, which emits a `t_start` snapshot with
        // zeroed flows before its substep loop.
        if let Some(first) = self.substeps.first() {
            traj.push(Snapshot {
                t: first.t0,
                int_state: IntState::from_vec(first.counts_before.clone()),
                real_state: RealState::from_vec(Vec::new()),
                flows: Flows::Int(vec![0; first.flows.len()]),
            });
            if !incidence_streams.is_empty() {
                incidence.push(vec![0.0; incidence_streams.len()]);
            }
        }

        for (s, rec) in self.substeps.iter().enumerate() {
            let t = rec.t0 + rec.dt_substep;
            traj.push(Snapshot {
                t,
                int_state: IntState::from_vec(coherent[s].clone()),
                // PGAS runs the chain-binomial backend (integer compartments
                // only); no real compartments to record.
                real_state: RealState::from_vec(Vec::new()),
                flows: Flows::Int(rec.flows.clone()),
            });
            // Per-substep incidence = the FlowSum projection over this substep's
            // flows. Additive across substeps; a downstream consumer cumulates
            // within an observation interval if it wants interval incidence.
            if !incidence_streams.is_empty() {
                incidence.push(
                    incidence_streams.iter()
                        .map(|(_, idxs)| idxs.iter()
                            .map(|&i| rec.flows[i] as f64)
                            .sum::<f64>())
                        .collect(),
                );
            }
        }
        Ok((traj, incidence))
    }
}

/// Number of equal-width time bins `CSMCDiagnostics::renewal_by_bin` resolves
/// renewal into.
///
/// Ten, so that the one number worth quoting on its own — renewal over the
/// early window, where path degeneracy bites first — is bin 0. It needs no
/// separate accumulator and therefore cannot disagree with the profile.
///
/// Fixed, not proportional to the series length, so the profile is comparable
/// across models and across particle counts: bin `b` is always the fraction of
/// the series from `b/10` to `(b+1)/10`, whatever `n_substeps` is.
pub const RENEWAL_BINS: usize = 10;

/// Accumulator for a per-substep yes/no decision resolved by position in the
/// trajectory: hits / trials in each of the [`RENEWAL_BINS`] tenths of the
/// series.
///
/// Two decisions are recorded through it, and the shared type is what makes
/// them readable against each other:
///
/// - **renewal** ([`CSMCDiagnostics::renewal_by_bin`]) — one trial per substep,
///   a hit when the traceback took that substep from a non-reference particle;
/// - **ancestor-sampling acceptance**
///   ([`CSMCDiagnostics::as_accept_by_bin`]) — one trial per substep where the
///   Eq.-(21) Metropolis step ran, a hit when it accepted.
///
/// The two rows are printed as a pair and read as a pair ("the prefix does not
/// renew — is that the splice never landing there?"), which is only meaningful
/// while bin `b` covers the same substeps in both. One type owning the index
/// arithmetic is what guarantees that, rather than copies of
/// `(s * RENEWAL_BINS / n_substeps)` that a later edit can move apart.
///
/// A third row is read against those two — the per-bin latent-path reduction
/// in `fit summary`, which keeps its own accumulator because it carries R-hat
/// and ESS per bin. It bins through [`PositionBins::bin_of`], the same
/// arithmetic without the counters.
///
/// Fixed-size arrays, so recording is a bounds-checked increment with no
/// allocation — renewal rides along in the traceback loop, which already walks
/// every substep, and acceptance in the ancestor-sampling branch.
#[derive(Clone, Debug)]
pub struct PositionBins {
    n_substeps: usize,
    hits: [usize; RENEWAL_BINS],
    trials: [usize; RENEWAL_BINS],
}

impl PositionBins {
    pub fn new(n_substeps: usize) -> Self {
        PositionBins { n_substeps, hits: [0; RENEWAL_BINS], trials: [0; RENEWAL_BINS] }
    }

    /// Which bin substep `s` of an `n_substeps` series falls in — the whole of
    /// the index arithmetic this type owns, exposed so a consumer that keeps
    /// its own per-bin accumulator (the `fit summary` latent-path reduction
    /// carries R-hat and ESS per bin, which `hits`/`trials` cannot hold) bins
    /// on the same boundaries instead of re-deriving them.
    ///
    /// `.min(RENEWAL_BINS - 1)` catches only `s == n_substeps - 1` when the
    /// division is exact; every other substep lands below it.
    #[inline]
    pub fn bin_of(s: usize, n_substeps: usize) -> usize {
        (s * RENEWAL_BINS / n_substeps).min(RENEWAL_BINS - 1)
    }

    /// Record one trial at substep `s`, `hit` iff it succeeded.
    /// Order-independent — the traceback walks backwards, the sampler forwards.
    #[inline]
    pub fn record(&mut self, s: usize, hit: bool) {
        debug_assert!(s < self.n_substeps, "substep {s} outside the series of {}", self.n_substeps);
        let b = Self::bin_of(s, self.n_substeps);
        self.trials[b] += 1;
        if hit {
            self.hits[b] += 1;
        }
    }

    /// Per-bin hit fraction. A bin with no trial reads `NaN`, not `0.0` — the
    /// convention [`CSMCDiagnostics::as_accept_rate`] already uses, and for the
    /// same reason: "nothing was tried here" and "nothing tried here succeeded"
    /// are different diagnoses, and collapsing them invents a degeneracy that
    /// was never observed.
    pub fn finish(&self) -> [f64; RENEWAL_BINS] {
        let mut out = [f64::NAN; RENEWAL_BINS];
        for ((slot, &hits), &trials) in out.iter_mut().zip(&self.hits).zip(&self.trials) {
            if trials > 0 {
                *slot = hits as f64 / trials as f64;
            }
        }
        out
    }
}

/// What the sweep's **filter** weight vector did at the observation substeps:
/// the record that separates a sweep which searched from one that could not.
///
/// # The condition
///
/// At an observation substep every particle is scored by the observation model,
/// the reference slot included. When every one of those scores is `-inf` the
/// weight vector carries nothing a draw can use, and both of its consumers
/// absorb that silently:
/// [`normalize_log_weights`](super::types::normalize_log_weights) hands the
/// next resample a uniform distribution no particle earned, and the sweep's
/// final categorical draw has nothing to select and returns the reference
/// slot's index. A sweep whose search found nothing therefore looks, to its
/// caller, exactly like a sweep that searched and legitimately kept the
/// reference — which is a common and correct outcome.
///
/// # Why this is data, and not the error the unconditional filter raises
///
/// [`check_pf_degeneracy`](super::degeneracy::check_pf_degeneracy) refuses the
/// analogous situation in `bootstrap_filter`. The asymmetry is deliberate, and
/// it follows from the two functions returning different things:
///
/// - `bootstrap_filter` must return `log p(y | theta)`. A window at which every
///   particle scores zero density makes that number exactly `-inf`, no
///   continuation recovers it, and the next resample would have to invent the
///   swarm it resamples from. Bailing discards nothing a caller could use.
/// - `csmc_as` returns a draw from a Markov kernel whose contract is invariance
///   of `p(X | theta, y)`. The reference slot's lineage is a legitimate output
///   of that kernel: it is the output whenever no free particle beats the
///   conditional path. The returned value is not wrong. Its silence is.
///
/// Refusing here would also refuse runs that recover. A collapsed sweep is
/// recoverable: the next `X|θ,y` move can replace a reference that explains
/// no observation, which is why `run_pgas` gives a chain that starts at `-inf`
/// one sweep (`start_at_zero_density`). So the sweep completes and the counts travel to
/// the caller, which is the layer that can decide what a run does about them.
///
/// # What a non-zero count does and does not say
///
/// It says the observation-weight selection had nothing to select at that
/// window. It does **not** say the sweep left the path untouched: ancestor
/// sampling runs earlier in the same substep, under a different weight vector
/// (`ancestor_log_w`), and an accepted splice re-anchors the reference slot on
/// another particle's prefix. The trajectory traced back from the reference
/// slot is then not the trajectory that went in.
/// [`CSMCDiagnostics::trajectory_renewal`] is the field that says whether the
/// path moved; this one says whether the final selection had a choice.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightCollapse {
    /// Observation substeps at which no particle — the reference slot included
    /// — carried a finite weight.
    pub n_windows: usize,
    /// Substep index of the first such window; `None` when there was none.
    ///
    /// The substep index rather than the observation index, so it reads in the
    /// same coordinate as [`CSMCDiagnostics::n_substeps`] and
    /// [`CSMCDiagnostics::renewal_by_bin`] and can be compared against them
    /// without a conversion.
    pub first_substep: Option<usize>,
    /// Fewest particles carrying a finite weight at any observation substep of
    /// this sweep. Equal to the particle count when the sweep has no
    /// observation substep at all, and `0` exactly when `n_windows > 0`.
    ///
    /// Kept alongside the count rather than reducing the condition to a
    /// boolean: a sweep that came within one particle of collapse
    /// (`min_alive == 1`) is indistinguishable from a healthy one on every
    /// other field, and that near miss is what the boolean discards.
    pub min_alive: usize,
    /// The filter's effective sample size at every observation of this
    /// sweep — `(Σw)²/Σw²` over the normalised weights, as
    /// [`ess_from_log_weights`] computes it — indexed like the observation
    /// slice `csmc_as` was given, so `ess_by_obs[i]` is the ESS of the weight
    /// vector `observations[i]` produced. `NaN` at an observation the sweep did
    /// not score (one the substep grid dropped, such as an observation at
    /// `t_start`); empty when the sweep scored nothing at all.
    ///
    /// Indexed by observation rather than carrying a time per entry because
    /// every retained sweep keeps its profile and the consumer already holds
    /// the observation slice: one `f64` per observation per sweep is the
    /// whole cost.
    ///
    /// `min_alive` counts particles whose weight is *finite*, and a finite
    /// weight can still be negligible: an observation that leaves one particle
    /// at relative weight 1 and the rest at e⁻²⁵ reads as "every particle
    /// alive" there, while the following resample copies that one particle
    /// into every slot. The ESS is what that resample actually draws from. An
    /// ESS of two or three out of thousands, sweep after sweep at the same
    /// observation, is the signature of a data point the model cannot reach —
    /// a re-issued count, a zero-floored revision — and it is invisible to
    /// `min_alive`. The whole profile is kept, not its minimum alone, because
    /// starvation concentrates at a few observations and the reader's question
    /// is *which*.
    pub ess_by_obs: Vec<f64>,
    /// The sweep's final trajectory draw found no positive weight and fell back
    /// to the reference slot's index.
    ///
    /// Separate from `n_windows > 0`, and not implied by it: a collapse
    /// anywhere but the last weight-setting substep is consumed by the
    /// following resample, which replaces it with a uniform distribution, and
    /// never reaches this draw. `n_windows > 0` with
    /// `final_draw_fell_back == false` is a different diagnosis from the two
    /// holding together.
    pub final_draw_fell_back: bool,
}

impl WeightCollapse {
    /// The reading of a sweep that never scored an observation: nothing
    /// collapsed, because nothing was weighed. The placeholder `run_pgas`
    /// needs for `csmc_sweeps_per_nuts == 0`.
    pub fn none(n_particles: usize) -> Self {
        WeightCollapse {
            n_windows: 0,
            first_substep: None,
            min_alive: n_particles,
            ess_by_obs: Vec::new(),
            final_draw_fell_back: false,
        }
    }

    /// The observation at which the filter's ESS was smallest, as
    /// `(observation index, ess)` — the first such observation on a tie, so
    /// the first one to reduce the swarm to that size is the one named.
    /// Unscored (`NaN`) entries are skipped; `None` when nothing was scored.
    pub fn min_ess(&self) -> Option<(usize, f64)> {
        self.ess_by_obs
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.is_nan())
            .fold(None, |best: Option<(usize, f64)>, (i, &e)| match best {
                Some((_, b)) if b <= e => best,
                _ => Some((i, e)),
            })
    }
}

/// Accumulator for [`WeightCollapse`] over a sweep's observation substeps.
///
/// A type rather than loose counters in `csmc_as`, for the same reason
/// [`PositionBins`] is one: the predicate "how many particles can this weight
/// vector be sampled from" is then written once, and the fields cannot be
/// updated out of step with each other.
#[derive(Clone, Debug)]
pub struct WeightCollapseTally {
    n_windows: usize,
    first_substep: Option<usize>,
    min_alive: usize,
    ess_by_obs: Vec<f64>,
}

impl WeightCollapseTally {
    /// `n_obs` is the length of the observation slice the sweep scores from;
    /// the profile starts as `NaN` there and each scored observation fills
    /// its own slot.
    pub fn new(n_particles: usize, n_obs: usize) -> Self {
        WeightCollapseTally {
            n_windows: 0,
            first_substep: None,
            min_alive: n_particles,
            ess_by_obs: vec![f64::NAN; n_obs],
        }
    }

    /// How many entries of `log_weights` a categorical draw has anything to
    /// select: the finite ones.
    ///
    /// `is_finite`, not `> -inf`, so a `NaN` weight counts as dead. A `NaN` is
    /// not a particle [`sample_categorical_log`] can return either, and
    /// calling it alive would report a swarm that is not there.
    #[inline]
    pub fn n_alive(log_weights: &[f64]) -> usize {
        log_weights.iter().filter(|w| w.is_finite()).count()
    }

    /// Record the weight vector produced at substep `s` by scoring observation
    /// `obs_idx`. Call only at a substep carrying an observation: between
    /// observations the weights are uniform by construction, and folding those
    /// in would report a swarm that was never scored.
    ///
    /// The ESS is taken here, where the vector is produced, for the same reason
    /// the alive count is: the following resample replaces the vector with a
    /// uniform one and leaves no trace of how few particles it drew from.
    pub fn record(&mut self, s: usize, obs_idx: usize, log_weights: &[f64]) {
        let alive = Self::n_alive(log_weights);
        self.min_alive = self.min_alive.min(alive);
        if alive == 0 {
            self.n_windows += 1;
            self.first_substep.get_or_insert(s);
        }
        // A fully dead vector reads 0.0 from `ess_from_log_weights`, so the
        // profile agrees with `n_windows` on the collapsed case without a
        // special branch.
        self.ess_by_obs[obs_idx] = super::types::ess_from_log_weights(log_weights);
    }

    /// Close the tally with the outcome of the sweep's final trajectory draw.
    ///
    /// `final_draw_fell_back` comes from the draw itself rather than being
    /// re-derived from the last weight vector, so the field cannot disagree
    /// with what the draw did.
    pub fn finish(self, final_draw_fell_back: bool) -> WeightCollapse {
        WeightCollapse {
            n_windows: self.n_windows,
            first_substep: self.first_substep,
            min_alive: self.min_alive,
            ess_by_obs: self.ess_by_obs,
            final_draw_fell_back,
        }
    }
}

/// Running mean of the ancestor weights' effective sample size over one
/// sweep's ancestor-sampling steps, for one side of the [`SpliceGuard`] mask.
///
/// A type rather than a loose sum-and-count pair, for the same reason
/// [`WeightCollapseTally`] is one: the rule deciding which steps the mean is
/// taken over is then written once and applies identically before and after the
/// mask, which is what makes the two numbers comparable at all.
#[derive(Clone, Copy, Debug, Default)]
pub struct AncestorEssMean {
    sum: f64,
    n_steps: usize,
}

impl AncestorEssMean {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fold in the effective sample size `(Σw)²/Σw²` of one ancestor-weight
    /// vector, as [`ess_from_log_weights`](super::types::ess_from_log_weights)
    /// computes it — on max-shifted weights, so a vector whose entries are all
    /// large and negative (the ordinary case at thousands of particles) does
    /// not underflow to a plausible small number.
    ///
    /// A vector with nothing selectable — every entry `-inf`, or one of them
    /// `NaN` — reads `0.0` there and is skipped, not folded in. That step
    /// measured nothing: it is not a concentration of zero, and averaging it in
    /// would pull the sweep's mean down using the steps that say nothing about
    /// concentration at all. Same rule as
    /// [`CSMCDiagnostics::as_accept_rate`] over zero proposals. The skipped
    /// steps are not lost: a step with at most one selectable weight is counted
    /// by [`CSMCDiagnostics::n_as_starved`], and one where the categorical had
    /// nothing at all by [`CSMCDiagnostics::n_degenerate`].
    pub fn record(&mut self, ancestor_log_w: &[f64]) {
        let ess = super::types::ess_from_log_weights(ancestor_log_w);
        if ess > 0.0 {
            self.sum += ess;
            self.n_steps += 1;
        }
    }

    /// The mean over the steps that had something to measure, or `NaN` when no
    /// step did — which is what `ancestor_sampling = false` reports, the
    /// density pass never having run.
    pub fn mean(&self) -> f64 {
        if self.n_steps == 0 {
            f64::NAN
        } else {
            self.sum / self.n_steps as f64
        }
    }

    /// Steps the mean is over.
    pub fn n_steps(&self) -> usize {
        self.n_steps
    }
}

/// How close to accepting a rejected ancestor-sampling proposal came:
/// `log α > LOG_ALPHA_NEAR`.
///
/// One nat below parity — a candidate whose spliced suffix carries at least
/// `e⁻¹ ≈ 0.37` of the reference's own suffix density, which the Metropolis coin
/// therefore accepts better than a third of the time. Named once because the
/// number is a reading convention and not a tuning knob: nothing in the sampler
/// branches on it, and moving it changes only what
/// [`CSMCDiagnostics::as_logalpha_near`] means.
///
/// One nat, rather than a value fitted to any run, because the question it
/// answers is qualitative — is there real mass near parity, or is the whole
/// distribution far below it? On the runs this instrument was built for the two
/// candidate answers are "clustered around −20" and "spread with mass near 0",
/// which no bar between roughly −0.1 and −5 would separate differently.
pub const LOG_ALPHA_NEAR: f64 = -1.0;

/// The ancestor-sampling acceptance ratio's own distribution over one sweep.
///
/// The Eq.-(21) Metropolis step compares the spliced suffix's density under the
/// proposed ancestor with the one under the current ancestry:
/// `log α = log s_prop − log s_ref`. The accept/reject outcome is already
/// counted ([`CSMCDiagnostics::n_as_accepted`]); this is the quantity behind it,
/// and it answers what the acceptance rate and the ancestor-weight ESS cannot.
/// The ESS says how the *proposal* chooses among candidates; this says why the
/// *accept test* refuses the one it chose:
///
/// - **clustered far below zero** (say around −20) — the reference's remaining
///   history is hopeless under any other ancestor, and no better-informed
///   proposal helps, because the candidates it would pick are refused for the
///   same reason;
/// - **spread, with real mass near zero** — the move is close to working, and a
///   proposal that preferred the candidates already near parity would land it.
///
/// Those have different remedies, and the acceptance rate is the same small
/// number in both.
///
/// # What is in the sample, and what is not
///
/// One entry per proposal whose ratio is a finite number — both suffix
/// densities positive, so the coin actually decided. The two other branches of
/// the accept test have no ratio to record:
///
/// - the proposed splice carries zero suffix density, refused outright and
///   counted by [`CSMCDiagnostics::n_as_refused_inadmissible`];
/// - the reference's own suffix carries zero density, in which case any finite
///   candidate is accepted outright. That is a state a chain inside the support
///   cannot be in; the branch exists as a backstop, not as a population.
///
/// They are excluded rather than entered as `∓∞` so every published value stays
/// finite, which is what keeps `NaN` meaning "no data" throughout — an infinite
/// median would serialize to JSON `null` and read as exactly the thing it is
/// not. [`CSMCDiagnostics::n_as_logalpha`] carries the sample size, so a reader
/// always has this sample against `n_as_proposed`.
#[derive(Clone, Debug, Default)]
pub struct AcceptRatioTally {
    /// Every finite `log α` of the sweep, in substep order. Kept rather than
    /// summarised online because a median cannot be accumulated in a scalar;
    /// one `f64` per proposal, and a sweep cannot propose more moves than it
    /// has substeps.
    log_alphas: Vec<f64>,
}

impl AcceptRatioTally {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fold in one proposal's acceptance ratio.
    ///
    /// A non-finite ratio is not recorded. The call site reaches this only on
    /// the branch where both suffix densities are positive, so the ordinary
    /// case is finite by construction — but `NaN` is representable as the
    /// difference of two finite densities that an upstream defect made
    /// nonsensical, and it must not reach the sample: the median sorts, and a
    /// `NaN` makes that comparison undefined. A diagnostic must not be able to
    /// abort a fit, so the guard is here rather than a `debug_assert!` that
    /// disappears in the build users run. Such a proposal is then absent from
    /// [`CSMCDiagnostics::n_as_logalpha`], which is what makes it visible: the
    /// count no longer accounts for every proposal.
    pub fn record(&mut self, log_alpha: f64) {
        if log_alpha.is_finite() {
            self.log_alphas.push(log_alpha);
        }
    }

    /// The median over the sweep's proposals, or `NaN` when it made none with a
    /// finite ratio.
    ///
    /// **The median, and deliberately not the mean.** `log α` is a log ratio
    /// with a heavy left tail: a sweep whose proposals sit mostly near −200 with
    /// a handful near −0.5 has a mean dominated by the hopeless ones, and would
    /// report "hopeless" of a distribution with real mass near parity — the
    /// exact opposite of the reading this exists to give. Do not add a mean
    /// beside it and do not swap one in: the mean is not a summary of this
    /// distribution, it is a summary of its tail.
    pub fn median(&self) -> f64 {
        let n = self.log_alphas.len();
        if n == 0 {
            return f64::NAN;
        }
        let mut xs = self.log_alphas.clone();
        xs.sort_by(|a, b| a.partial_cmp(b).expect("finite by construction"));
        if n.is_multiple_of(2) {
            (xs[n / 2 - 1] + xs[n / 2]) / 2.0
        } else {
            xs[n / 2]
        }
    }

    /// Fraction of the sweep's proposals within [`LOG_ALPHA_NEAR`] of parity, or
    /// `NaN` when it made none with a finite ratio.
    ///
    /// Carried beside the median because the two see different things: a
    /// distribution can have a hopeless median and still put a tenth of its mass
    /// near parity, which is a proposal problem and not a target problem.
    pub fn near_frac(&self) -> f64 {
        let n = self.log_alphas.len();
        if n == 0 {
            return f64::NAN;
        }
        let near = self.log_alphas.iter().filter(|&&a| a > LOG_ALPHA_NEAR).count();
        near as f64 / n as f64
    }

    /// Proposals the two statistics are over.
    pub fn n(&self) -> usize {
        self.log_alphas.len()
    }
}

/// Diagnostics from one CSMC-AS sweep.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CSMCDiagnostics {
    /// Fraction of traceback substeps from non-reference particles.
    /// Near 0% = path degeneracy (reference never replaced, CSMC broken).
    /// Near 50%+ = healthy trajectory renewal.
    pub trajectory_renewal: f64,
    /// The same renewal, resolved in time: bin `b` is the fraction of the
    /// substeps in the `b`-th tenth of the series that the traceback took from
    /// a non-reference particle. `NaN` for a bin holding no substep.
    ///
    /// This is the diagnostic the particle-Gibbs literature recommends in place
    /// of a rule for choosing the particle count `N`, of which there is none:
    /// Chopin & Singh (2015, *Bernoulli* 21:1855-1883) prove uniform ergodicity
    /// for particle Gibbs existentially, with no rate in `N`, and Lindsten,
    /// Jordan & Schön (2014, *JMLR* 15:2145-2184) call informative rates in `N`
    /// open. Both recommend instead plotting the update rate of the state xₜ
    /// against t — LJS Figure 1 (PG vs PGAS, N ∈ {5, 20, 100, 1000}, T = 400).
    ///
    /// Averaged over sweeps, this vector is that plot. The shape is what the
    /// aggregate throws away: under path degeneracy the update rate is ≈0 early
    /// and rises to 1 near the end of the series, because every lineage has
    /// coalesced onto the reference by the time the traceback reaches the early
    /// states — and `trajectory_renewal` scores such a sweep identically to one
    /// renewed uniformly in t. Early-time degeneracy is the failure ancestor
    /// sampling exists to fix, and the early states are where the parameters
    /// governing initial conditions and early dynamics get their information.
    pub renewal_by_bin: [f64; RENEWAL_BINS],
    /// Number of substeps where all ancestor weights were -inf.
    pub n_degenerate: usize,
    /// Substeps where a resampling actually drew a new ancestry — i.e. where
    /// the incoming weights were not all equal. Between observations they are,
    /// so this counts the observation boundaries the sweep consumed, which is
    /// not the number of observations: the weights an observation produces are
    /// consumed by the following substep, so a terminal observation sets
    /// weights that only ever feed the final trajectory draw.
    pub n_resampled: usize,
    /// Substeps where ancestor sampling was skipped because no resampling drew
    /// an ancestry there (the move is valid only where one was drawn; see the
    /// `did_resample` gate in `csmc_as`). This is the mixing cost of that rule:
    /// this plus `n_resampled` is the total substep count, and only the latter
    /// offers the reference a chance to renew.
    pub n_as_skipped_no_resample: usize,
    /// Total substeps.
    pub n_substeps: usize,
    /// Substeps where the Eq.-(17) proposal named an ancestor other than the
    /// reference's current one, so the LJS Eq.-(21) Metropolis step actually
    /// ran. The denominator of the ancestor-sampling acceptance rate.
    ///
    /// Distinguishes "ancestor sampling is proposing moves that get rejected"
    /// from "ancestor sampling never proposes a move at all" — the latter is
    /// the `SpliceGuard` masking every alternative, which looks identical in
    /// `trajectory_renewal` but has a completely different cause.
    pub n_as_proposed: usize,
    /// Of `n_as_proposed`, how many the Metropolis step accepted. Numerator of
    /// the ancestor-sampling acceptance rate.
    pub n_as_accepted: usize,
    /// [`Self::as_accept_rate`] resolved by position in the
    /// trajectory: bin `b` is the fraction of the Eq.-(21) Metropolis steps
    /// that ran in the `b`-th tenth of the substep series and accepted. `NaN`
    /// for a bin where the step never ran — no proposal there is no data, not
    /// an acceptance rate of zero, and the bins where the move is never even
    /// offered are the diagnostic ones.
    ///
    /// The same ten bins, indexed the same way, as
    /// [`Self::renewal_by_bin`] — both go through [`PositionBins`] — so the two
    /// rows describe the same substeps and can be read against each other. That
    /// pairing is the point: renewal says *where* the path stopped moving, this
    /// says whether the ancestor move was ever offered there and, if so, whether
    /// it landed.
    ///
    /// The sweep-level [`Self::as_accept_rate`] averages over exactly the
    /// gradient worth measuring. The mechanistic claim under test is that
    /// grafting the reference's prefix onto another particle gets harder the
    /// further back it happens, because more subsequent recorded history has to
    /// remain plausible under the spliced ancestor — so a profile that *falls*
    /// toward `b0` is that claim's signature, and a *flat* profile refutes it:
    /// the same rate everywhere is a proposal mismatched to the target
    /// uniformly in time, not a suffix that gets harder to keep. One scalar
    /// cannot separate those, and they have different remedies
    /// (`docs/diagnosing-fits.md`).
    pub as_accept_by_bin: [f64; RENEWAL_BINS],
    /// Median of `log α = log s_prop − log s_ref` over this sweep's
    /// ancestor-sampling proposals — the Eq.-(21) acceptance ratio itself,
    /// rather than the accept/reject outcome it produced. `NaN` when the sweep
    /// made no proposal with a finite ratio.
    ///
    /// Answers what [`Self::as_accept_rate`] and the ancestor-weight ESS cannot:
    /// the ESS says how the proposal *chooses*, this says why the accept test
    /// *rejects*. Clustered around −20, the reference's remaining history is
    /// hopeless under any other ancestor and no proposal can help; spread with
    /// real mass near zero, the move is close to working and a better-informed
    /// proposal would pick the winners. Different remedies, the same low
    /// acceptance rate.
    ///
    /// **The median, never the mean.** A log ratio with a heavy left tail has a
    /// mean dominated by its hopeless cases: mostly −200 with a few near −0.5
    /// averages to "hopeless" on a distribution that has real mass near parity,
    /// which is the opposite of the reading being sought. The reason is
    /// recorded here so it is not "restored" as an oversight.
    ///
    /// Over the proposals whose ratio is a finite number — see
    /// [`AcceptRatioTally`] for the two branches that have no ratio to record,
    /// and [`Self::n_as_logalpha`] for the sample size.
    pub as_logalpha_median: f64,
    /// Fraction of the same proposals with `log α` above
    /// [`LOG_ALPHA_NEAR`] — how much of the distribution sits close enough to
    /// parity that the Metropolis coin accepts it better than a third of the
    /// time. `NaN` when the sweep made no proposal with a finite ratio.
    ///
    /// Beside [`Self::as_logalpha_median`] because the two see different things:
    /// a hopeless median with a tenth of the mass near parity is a proposal that
    /// is finding winners and failing to prefer them, which the median alone
    /// reads as uniformly hopeless.
    pub as_logalpha_near: f64,
    /// Proposals this sweep whose acceptance ratio was a finite number —
    /// the denominator of [`Self::as_logalpha_median`] and
    /// [`Self::as_logalpha_near`], and never larger than [`Self::n_as_proposed`].
    ///
    /// Published rather than left to be inferred: the gap to `n_as_proposed` is
    /// the proposals refused with no ratio at all, and without it a `near`
    /// fraction of 0.6 cannot be told from one measured over 5% of the sweep's
    /// proposals.
    pub n_as_logalpha: usize,
    /// Of `n_as_proposed`, how many were rejected because the exact suffix
    /// ratio was zero-density — a candidate the cheap screened weight admitted
    /// but the full ratio refused.
    ///
    /// Separated from the coin-flip rejections because the two say different
    /// things: an inadmissible rejection is the target's support asserting
    /// itself (a correct rejection), whereas a large
    /// coin-flip rejection rate at finite ratios means the proposal is simply
    /// badly matched to the target and mixing is paying for it.
    pub n_as_refused_inadmissible: usize,
    /// Whether the sweep's observation weights ever collapsed to
    /// nothing, and how close they came. [`WeightCollapse`] carries the
    /// condition, the argument for reporting it rather than refusing the
    /// sweep, and what a non-zero count does not claim.
    pub weight_collapse: WeightCollapse,
    /// Mean, over this sweep's ancestor-sampling steps, of the fraction of the
    /// ensemble with a finite Eq.-(17) ancestor weight before the
    /// [`SpliceGuard`] mask — particles that are both alive at the preceding
    /// observation and able to host the reference's recorded flows and noise
    /// (the −inf cases of [`log_transition_density_substep`]). `NaN` when no AS
    /// step ran.
    ///
    /// This is the "starvation" instrument for the ancestor move: the
    /// categorical can only ever choose among these particles, so a fraction
    /// near `1/n_particles` (the reference alone) says the move is starved by
    /// the density's support, not by the Metropolis ratio — a different
    /// diagnosis from a low [`Self::as_accept_rate`], and the one that decides
    /// whether a cheaper AS proposal (screen-then-exact vs multiple-try) can
    /// work at all. Counters only: no RNG is consumed and trajectories are
    /// bit-identical with and without them.
    pub as_finite_frac: f64,
    /// As [`Self::as_finite_frac`], after the [`SpliceGuard`] mask — the
    /// fraction actually selectable by the categorical. The gap between the
    /// two is what the guard's backward-feasibility screen removes on top of
    /// the density's own support.
    pub as_admissible_frac: f64,
    /// Mean, over this sweep's ancestor-sampling steps, of the
    /// effective sample size `(Σw)²/Σw²` of the Eq.-(17) ancestor weights
    /// *before* the [`SpliceGuard`] mask. `NaN` when no step this sweep had a
    /// selectable weight to measure (`ancestor_sampling = false`, or no
    /// substep drew an ancestry).
    ///
    /// **Units: particles, not a fraction.** Its two neighbours
    /// ([`Self::as_finite_frac`], [`Self::as_admissible_frac`]) are fractions
    /// of `n_particles`; this is an effective particle count on the same scale
    /// as `n_particles` itself, so it is read against
    /// `as_finite_frac × n_particles` — the candidates it is an effective count
    /// *of*. An ESS of 3.1 is uninterpretable without that denominator: out of
    /// four candidates it is unremarkable, out of 1,150 it is a categorical
    /// with one real choice.
    ///
    /// A count says how many candidates exist; this says how many the
    /// categorical can reach, and on a real fit the two come apart by orders of
    /// magnitude. If one particle takes almost all the mass, the ancestor move
    /// draws it nearly every time and cannot renew the reference's prefix
    /// however many candidates are nominally admissible.
    pub as_ess_pre: f64,
    /// As [`Self::as_ess_pre`], after the [`SpliceGuard`] mask — the
    /// effective number of ancestors the categorical actually draws from. Also
    /// a particle count, read against `as_admissible_frac × n_particles`.
    ///
    /// Reported *alongside* the pre-mask value, never in place of it, because the
    /// guard can lower the count and raise the ESS in the same step: removing a
    /// dominant but backward-infeasible candidate leaves fewer candidates
    /// spread more evenly. Eight particles at normalised weights
    /// `[0.90, 0.04, 0.02, 0.02, 0.01, 0.01, -inf, -inf]` read 6 finite at ESS
    /// 1.23; masking the 0.90 reads 5 admissible at ESS 3.85 — the count fell
    /// and the ESS rose four-fold. A post-mask number on its own cannot
    /// separate "the density concentrates the draw" (the proposal needs
    /// improving) from "the guard concentrates it" (the guard's
    /// backward-feasibility screen is the bottleneck), and those have different
    /// remedies.
    pub as_ess_post: f64,
    /// Ancestor-sampling steps where at most one ancestor weight survived the
    /// mask — the reference itself, or nothing — so no alternative ancestor
    /// existed and the move could not have fired regardless of the ratio.
    /// Denominator: `n_resampled`.
    pub n_as_starved: usize,
}

impl CSMCDiagnostics {
    /// Ancestor-sampling Metropolis acceptance rate, or `NaN` when the step
    /// never ran this sweep.
    ///
    /// `NaN` and `0.0` are different diagnoses and must not be collapsed:
    /// `NaN` means no alternative ancestor was ever proposed (the screened
    /// weights left only the reference's own lineage admissible), while `0.0`
    /// means alternatives were proposed every time and the exact ratio refused
    /// all of them. Both flatten `trajectory_renewal`; only the second implicates
    /// the acceptance ratio.
    pub fn as_accept_rate(&self) -> f64 {
        if self.n_as_proposed == 0 {
            f64::NAN
        } else {
            self.n_as_accepted as f64 / self.n_as_proposed as f64
        }
    }
}

/// Decomposed complete-data log-likelihood components.
#[derive(Clone, Debug)]
pub struct LogLikComponents {
    /// Sum of all components.
    pub total: f64,
    /// Sum of per-substep transition densities.
    pub transition: f64,
    /// Sum of observation densities (joint_obs_weight).
    pub observation: f64,
    /// [`Self::observation`] resolved by stream: entry `i` is the observation
    /// log-density of declared stream `i`, summed over that stream's own
    /// observation times (and over its strata, for an indexed stream). Length
    /// `MultiStreamObsModel::n_streams()`; empty only when the model declares no
    /// stream.
    ///
    /// The two are the same numbers added in a different order — `observation`
    /// sums time-major, this sums stream-major — so they agree only to
    /// floating-point reassociation, not bitwise. `observation` is the value
    /// that enters `total`.
    ///
    /// Reported per stream in the sweep trace (`obs_ll_<stream>`) because the
    /// collapsed scalar cannot answer which stream a fit is straining against.
    pub observation_per_stream: Vec<f64>,
    /// `log p(x₀ | θ)` — the density of the trajectory's own initial state
    /// under the laws the model declares (`init { I ~ poisson(rate = I0) }`).
    /// Zero for a model whose `init {}` is entirely deterministic, and zero
    /// there because there is no law, not because the term was dropped.
    ///
    /// Reported on its own in the sweep trace (`initial_state_ll`), not left to
    /// be recovered by subtracting `transition_ll` and `obs_ll` from the total:
    /// a component of the target that is visible only by subtraction is one a
    /// reader of the trace does not see.
    pub initial_state: f64,
}

/// Result of one Gibbs sweep.
#[derive(Clone, Serialize, Deserialize)]
pub struct PGASSweep {
    /// The 0-based sweep index this draw came from. Carried so the persisted
    /// posterior (`draws.tsv`) can key each draw `(chain, sweep)` and join to
    /// the smoothed `trajectories.tsv` (which keys on the same sweep number) —
    /// the `(θ, X)` pairing. Recorded, not re-derived from burn-in/thin, so the
    /// key can't drift from the retention rule.
    pub sweep: usize,
    pub params: Vec<f64>,
    pub log_complete_data_ll: f64,
    pub accepted: Vec<bool>,
    pub csmc_diag: CSMCDiagnostics,
    pub proposal_sds: Vec<f64>,
    /// Transition component of the complete-data log-likelihood.
    pub transition_ll: f64,
    /// Observation component of the complete-data log-likelihood.
    pub obs_ll: f64,
    /// [`Self::obs_ll`] resolved by declared stream, in the observation model's
    /// stream order — one entry per stream, each the sum over that stream's own
    /// observation times and strata. Written to the sweep trace as
    /// `obs_ll_<stream>`.
    ///
    /// Populated on every sweep: the sweep evaluates the whole likelihood, so a
    /// stream on its own cadence still contributes its own sum here. Sums to
    /// `obs_ll` up to floating-point reassociation — the two orders differ, so
    /// the agreement is to round-off, not bitwise.
    pub obs_ll_per_stream: Vec<f64>,
    /// Initial-state component `log p(x₀ | θ)` of the complete-data
    /// log-likelihood — the density of the sweep's own `x₀` under the laws
    /// declared in `init { }`. Zero for a deterministic `init { }`.
    ///
    /// Recorded as its own field for the same reason it gets its own trace
    /// column: a term recoverable only by subtracting the other two from the
    /// total is one nobody looks at until a fit is already wrong.
    pub initial_state_ll: f64,
    /// Per-sweep NUTS diagnostics for the cold chain's `θ|X` update.
    /// Zero on the non-gradient (random-walk MH) proposal path, which takes no
    /// NUTS step.
    pub nuts: NutsSweepDiag,
}

/// Cold-chain NUTS telemetry recorded once per Gibbs sweep — the standard HMC
/// diagnostic set, surfaced so PGAS geometry/leapfrog cost is observable.
/// All from the chain's single `nuts_step` per sweep.
#[derive(Clone, Copy, Default, Serialize, Deserialize)]
pub struct NutsSweepDiag {
    /// Doublings of the NUTS tree this sweep.
    pub tree_depth: usize,
    /// Leapfrog steps taken this sweep.
    pub n_leapfrog: usize,
    /// Step size used for this sweep's integration (pre-adaptation update).
    pub step_size: f64,
    /// Mean Metropolis acceptance probability across the tree.
    pub accept_stat: f64,
    /// Divergent transitions this sweep (0 or 1 — one NUTS step per sweep).
    pub n_divergent: usize,
    /// Initial Hamiltonian energy `H0` (for E-BFMI).
    pub energy: f64,
}

/// Full PGAS result.
pub struct PGASResult {
    pub sweeps: Vec<PGASSweep>,
    pub final_trajectory: PGASTrajectory,
    pub acceptance_rates: Vec<f64>,
    /// Resume state for chain continuation. Populated at end of every run.
    pub resume_state: ChainResumeState,
    /// NUTS divergent transitions across the full run (burn-in + sampling).
    /// Stan-style diagnostic: any post-burn-in divergence is a correctness
    /// signal worth gating on. On a resumed chain this and the three counts
    /// below cover the whole chain, the base's sweeps included
    /// ([`NutsCounts`] rides in the resume state).
    pub n_divergent_total: usize,
    /// NUTS divergent transitions accumulated only over post-burn-in sweeps,
    /// the count Stan reports — burn-in divergences are expected during
    /// step-size adaptation.
    pub n_divergent_post_burn: usize,
    /// Sweeps that hit max_treedepth across the full run.
    pub n_max_treedepth_total: usize,
    /// Sweeps that hit max_treedepth post-burn-in.
    pub n_max_treedepth_post_burn: usize,
    /// Where this chain's initial reference trajectory `X₀` came from, on a
    /// fresh start; `None` when the chain resumed (the restored trajectory was
    /// produced by an earlier call). `ForwardDraw(..)` means the unconditional
    /// SMC pass could not produce a valid path.
    pub init_source: Option<InitSource>,
}

/// Serializable chain state for `--resume`. Saved to `chain_N/resume_state.bin`
/// via bincode at end of every PGAS run, enabling continuation without
/// re-doing burn-in or mass matrix adaptation.
#[derive(Clone, Serialize, Deserialize)]
pub struct ChainResumeState {
    /// Config hash — only resume if the statistical problem matches.
    pub config_hash: String,
    /// Number of sweeps completed (resume starts from here).
    pub completed_sweeps: usize,
    /// Current parameter values (natural scale, full model param vector).
    pub params: Vec<f64>,
    /// Current transformed parameters (z-scale for NUTS).
    pub transformed: Vec<f64>,
    /// Reference trajectory from the last CSMC sweep.
    pub trajectory: PGASTrajectory,
    /// Adapted mass matrix (NUTS).
    pub mass_matrix: super::nuts::MassMatrix,
    /// Adapted step size (NUTS).
    pub nuts_step_size: f64,
    /// Adapted proposal SDs on log scale (MH-within-Gibbs).
    pub log_proposal_sd: Vec<f64>,
    /// Running acceptance counts per parameter.
    pub total_accepted: Vec<usize>,
    /// The NUTS divergence and tree-depth counts so far. A resumed run's
    /// findings judge them against every post-burn-in sweep of the chain,
    /// the base's included, so they continue from here as `total_accepted`
    /// does.
    pub nuts_counts: NutsCounts,
    /// Estimated parameter (or active coordinate) names in the same order as
    /// `transformed`. Used to match z-values to the correct parameters on
    /// resume, since HashMap iteration order is non-deterministic.
    /// When it is empty, `restore_z_values` recomputes every z from `params`.
    pub param_names: Vec<String>,
    /// Canonical parameter-plan fingerprint (`ParameterPlan::fingerprint()`),
    /// verified on exact resume so a chain cannot resume under a different
    /// reparameterization.
    pub plan_fingerprint: String,
}

/// A chain's NUTS divergences and sweeps at the tree-depth cap, over the
/// whole run and over its post-burn-in sweeps only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NutsCounts {
    pub n_divergent: usize,
    pub n_divergent_post_burn: usize,
    pub n_max_treedepth: usize,
    pub n_max_treedepth_post_burn: usize,
}

/// Where each observation is scored on the PGAS substep grid: the substep whose
/// end coincides with its time, or — for an observation at `t_start` — the
/// origin, after the origin batch and before substep 0, as the bootstrap
/// filter scores it.
///
/// Built once from observation times and dt, then passed to
/// `complete_data_loglik`, `csmc_as`, and `complete_data_loglik_grad`
/// to avoid rebuilding each call.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ObsAtSubstep {
    by_substep: std::collections::HashMap<usize, usize>,
    at_origin: Option<usize>,
}

impl ObsAtSubstep {
    pub fn new() -> Self {
        Self::default()
    }
    /// The observation scored at the end of substep `s`, if any.
    pub fn get(&self, s: &usize) -> Option<&usize> {
        self.by_substep.get(s)
    }
    /// Score observation `obs_idx` at the end of substep `s`.
    pub fn insert(&mut self, s: usize, obs_idx: usize) -> Option<usize> {
        self.by_substep.insert(s, obs_idx)
    }
    pub fn contains_key(&self, s: &usize) -> bool {
        self.by_substep.contains_key(s)
    }
    /// The substeps an observation is scored at (the origin excluded).
    pub fn keys(&self) -> impl Iterator<Item = &usize> {
        self.by_substep.keys()
    }
    /// `(substep, observation)` pairs (the origin excluded).
    pub fn iter(&self) -> impl Iterator<Item = (&usize, &usize)> {
        self.by_substep.iter()
    }
    /// The observation scored at the origin (`t_start`), if any.
    pub fn at_origin(&self) -> Option<usize> {
        self.at_origin
    }
    /// Score observation `obs_idx` at the origin.
    pub fn set_at_origin(&mut self, obs_idx: usize) {
        self.at_origin = Some(obs_idx);
    }
    /// Number of scored observations, the origin's included.
    pub fn len(&self) -> usize {
        self.by_substep.len() + usize::from(self.at_origin.is_some())
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Build the substep→observation index mapping (Snap policy).
///
/// Rejects sub-`dt` observation collisions. Two distinct, strictly-
/// increasing observation times closer together than `dt` round to the same
/// substep index (`interval_steps` is round-to-nearest), so they would collide
/// on the same `ObsAtSubstep` key — and the last-wins `map.insert` would
/// silently drop one observation from the PGAS likelihood, biasing the
/// posterior. The dt-independent increasing-times guard
/// (`validate_obs_times_increasing`) does not catch this, so we detect the
/// collision here, at grid construction, with an actionable message.
pub fn build_obs_at_substep(
    observations: &[Observation],
    t_start: f64,
    dt: f64,
) -> Result<ObsAtSubstep, crate::error::SimError> {
    let mut map = ObsAtSubstep::new();
    // Track which observation last claimed each substep so a collision can
    // name both offending times in the diagnostic.
    let mut claimant: std::collections::HashMap<usize, f64> =
        std::collections::HashMap::new();
    for (obs_idx, obs) in observations.iter().enumerate() {
        let s = crate::time::interval_steps(t_start, obs.time, dt);
        if s == 0 {
            // Scored at the origin, after the effects at t_start.
            if let Some(prev) = map.at_origin() {
                return Err(crate::error::SimError::Validation(format!(
                    "observation times {} and {} are closer than dt = {} to t_start = {}; \
                     PGAS steps only on its grid t_start + k·dt, so both would be scored \
                     at t_start and one silently dropped from the likelihood. Choose a dt \
                     for which every observation time is t_start plus a whole number of \
                     steps, or a dt finer than the smallest gap between observations.",
                    observations[prev].time, obs.time, dt, t_start
                )));
            }
            map.set_at_origin(obs_idx);
        } else {
            if let Some(prev_time) = claimant.insert(s - 1, obs.time) {
                return Err(crate::error::SimError::Validation(format!(
                    "observation times {} and {} are closer than dt = {} and round \
                     to the same substep ({}); PGAS steps only on its grid \
                     t_start + k·dt, so they collide and one observation would be \
                     silently dropped from the likelihood. Choose a dt for which every \
                     observation time is t_start plus a whole number of steps, or a dt \
                     finer than the smallest gap between observations.",
                    prev_time, obs.time, dt, s - 1
                )));
            }
            map.insert(s - 1, obs_idx);
        }
    }
    Ok(map)
}

/// The realized substep grid for one PGAS run: per-substep `(t0, dt_substep)`
/// plus the substep→observation-index map. Built once per run from the
/// observation times, the nominal `dt`, and the alignment policy; the reference
/// trajectory, the CSMC free particles, and the density consumers all tile time
/// against this one grid, so they agree by construction.
#[derive(Clone, Debug, PartialEq)]
pub struct SubstepGrid {
    /// `(t0, dt_substep)` for each substep, chronological. `t0` is computed
    /// drift-free via `Schedule::substep_time` (`window_start + s·dt`, one
    /// multiply — never accumulated), so a time-inhomogeneous rate samples
    /// bounded-error instants.
    pub steps: Vec<(f64, f64)>,
    /// substep index → observation index: the substep whose end coincides with
    /// that observation time (where the likelihood is scored).
    pub obs_at_substep: ObsAtSubstep,
}

/// Build the substep grid over `[t_start, last_obs]` under the alignment policy.
/// The Exact arm materializes the [`Schedule::substeps`] walk, the drift-free
/// inner walk the bootstrap PF and IF2 iterate, so PGAS places substep
/// boundaries where `Schedule` does; the negligible-step floor is
/// `schedule::MIN_STEP_EPS`.
///
/// * `Snap`: the uniform grid (`t_start + s·dt`, full `dt`) with the obs map from
///   [`build_obs_at_substep`] (obs rounded onto the grid).
/// * `Exact`: loop obs windows over `Schedule::substeps`. Each window yields
///   drift-free `t0 = substep_time(window_start, s)` substeps clipped to its obs;
///   the obs is scored on the window's final clipped substep. At dt=1.0 (and any
///   window that is an integer multiple of `dt`) this is bit-identical to `Snap`;
///   at non-power-of-2 `dt` the final step of an on-grid window differs from
///   `Snap` by ≤1 ULP, a drift bounded to one window, in exchange for landing
///   *exactly* on every observation.
pub fn build_substep_grid(
    t_start: f64,
    dt: f64,
    observations: &[Observation],
    policy: StepPolicy,
) -> Result<SubstepGrid, SimError> {
    let last_obs = observations.last().map(|o| o.time).unwrap_or(t_start);
    match policy {
        StepPolicy::Snap => {
            let n = crate::time::interval_steps(t_start, last_obs, dt);
            let steps = (0..n).map(|s| (t_start + s as f64 * dt, dt)).collect();
            let obs_at_substep = build_obs_at_substep(observations, t_start, dt)?;
            Ok(SubstepGrid { steps, obs_at_substep })
        }
        StepPolicy::Exact => {
            let obs_times: Vec<f64> = observations.iter().map(|o| o.time).collect();
            // No effect boundaries: the producers fire the effect plan by
            // substep index on the dt grid, and `pgas_effect_plan` refuses an
            // effect-bearing model on a grid this walk has re-tiled.
            let schedule = Schedule::new(dt, last_obs, StepPolicy::Exact, Vec::new(), Vec::new())
                .with_obs(obs_times);
            // Loop obs windows and collect each window's drift-free substeps
            // into the flat grid; the obs lands on the window's last substep.
            let mut steps: Vec<(f64, f64)> = Vec::new();
            let mut obs_at_substep = ObsAtSubstep::new();
            let mut cur = Cursor::default();
            let mut window_start = t_start;
            let mut idx = 0usize;
            while let Some(obs_t) = schedule.obs_time(&cur) {
                let wcur = Cursor { obs_idx: cur.obs_idx, ..Default::default() };
                let mut last_idx = None;
                for (t0, step_dt, _) in schedule.substeps(wcur, window_start) {
                    steps.push((t0, step_dt));
                    last_idx = Some(idx);
                    idx += 1;
                }
                match last_idx {
                    // The obs is scored on the window's last (boundary-clipped)
                    // substep. Coincident obs are rejected upstream, so the key is
                    // fresh.
                    Some(li) => {
                        let prev = obs_at_substep.insert(li, cur.obs_idx);
                        debug_assert!(
                            prev.is_none(),
                            "exact grid: substep {li} claimed twice (obs collision)"
                        );
                    }
                    // A window that yields no substep is an observation at the
                    // window's start. Strictly increasing observation times
                    // (validated upstream) leave only obs(0) == t_start: scored
                    // at the origin, after the effects at t_start, and the
                    // walk goes on to the next observation.
                    None if idx == 0 && obs_at_substep.at_origin().is_none() => {
                        obs_at_substep.set_at_origin(cur.obs_idx);
                    }
                    None => {
                        return Err(SimError::Validation(format!(
                            "pgas: observation {} at t = {obs_t} yields no substep after \
                             t = {window_start}; observation times must be strictly \
                             increasing",
                            cur.obs_idx
                        )));
                    }
                }
                window_start = obs_t; // re-anchor at the exact obs time
                cur.pass_obs();
            }
            Ok(SubstepGrid { steps, obs_at_substep })
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// Transition density
// ═══════════════════════════════════════════════════════════════════

/// Build the effective-rate list for one source group, advancing `gamma_idx`.
///
/// Returns `(probs, total_rate)` where `probs[k] = (tr_idx, effective_rate)`.
/// The `effective_rate` for an overdispersed transition is `per_capita * g`
/// where `g = gammas[gamma_idx]`; `gamma_idx` is advanced once per
/// overdispersed transition with rate above RATE_EPSILON, in the same order
/// that `step_one` pushes to `gamma_used`.
///
/// Returns `Err(f64::NEG_INFINITY)` when a transition has rate=0 but nonzero
/// flow, which is an impossible state — the density is zero and the caller
/// should propagate NEG_INFINITY immediately.
fn compute_source_group_probs(
    group: &[usize],
    flows: &[u64],
    propensities: &[f64],
    is_determ: &[bool],
    sigma_sq_by_tr: &[Option<f64>],
    shared_driver_by_tr: &[Option<usize>],
    gammas: &[f64],
    gamma_idx: &mut usize,
    n_src: i64,
) -> Result<(Vec<(usize, f64)>, f64), f64> {
    let mut probs: Vec<(usize, f64)> = Vec::new();
    let mut total_rate = 0.0_f64;

    for &tr_idx in group {
        let rate = propensities[tr_idx];
        if rate <= RATE_EPSILON {
            if flows[tr_idx] > 0 && rate <= 0.0 {
                // This branch is reached during CSMC ancestor sampling
                // whenever a free particle's pre-step state has n_src=0 (or
                // otherwise zero rate) for a transition that fired in the
                // reference's flow record. The conditional density is zero
                // and the particle is excluded from the ancestor categorical,
                // which is an expected outcome, so it logs at debug level. An
                // `iota` term in the rate would be the remedy only when the
                // *trajectory's own* (counts_before, flows) pair disagrees,
                // not for ancestor-sampling state/flow pairings across
                // particles.
                log::debug!(
                    "log_transition_density_substep: transition {} has rate=0 \
                     against this counts_before but flow={} in the scored record \
                     — returning -inf (legitimate density of zero, e.g. ancestor \
                     sampling pairing a particle's state with the reference's flows).",
                    tr_idx, flows[tr_idx],
                );
                return Err(f64::NEG_INFINITY);
            } else if flows[tr_idx] > 0 {
                // Near-zero rate with nonzero flow: include with tiny rate.
                let per_capita = rate / n_src as f64;
                total_rate += per_capita;
                probs.push((tr_idx, per_capita));
                continue;
            }
            continue;
        }
        if is_determ[tr_idx] { continue; }

        let per_capita = rate / n_src as f64;
        let effective = if let Some(d_idx) = shared_driver_by_tr[tr_idx] {
            // Shared environmental driver: read from the fixed prefix
            // `gammas[0..n_drivers]` without advancing `gamma_idx`.
            per_capita * gammas[d_idx]
        } else if sigma_sq_by_tr[tr_idx].is_some() {
            // Consume one gamma per unshared overdispersed transition — same order as step_one.
            let g = if *gamma_idx < gammas.len() { gammas[*gamma_idx] } else { 1.0 };
            *gamma_idx += 1;
            per_capita * g
        } else {
            per_capita
        };
        total_rate += effective;
        probs.push((tr_idx, effective));
    }

    Ok((probs, total_rate))
}

/// Log-density for the total-exits Binomial and the multinomial split.
///
/// Evaluates:
///   log Binom(n_exit; n_src, p_total)
///   + Σ_{k=0}^{K-2} log Binom(flow_k; remaining_k, p_split_k)
///
/// where `p_total = 1 - exp(-total_rate * dt)` and
/// `p_split_k = eff_rate_k / rate_remaining_k`. Returns NEG_INFINITY if
/// the observed counts are incompatible with `probs` (impossible partition).
fn exit_and_split_log_density(
    n_src: i64,
    n_exit: u64,
    total_rate: f64,
    dt: f64,
    probs: &[(usize, f64)],
    flows: &[u64],
    src_local: usize,
) -> f64 {
    // Stable (p, q) primitive, clamped variant: the binomial density and the
    // NUTS gradient need p strictly inside (0, 1).
    let (p_total, _q) = super::numerics::prob_q_from_rate_dt_clamped(total_rate, dt, BINOM_PROB_EPS);
    let binom_total = binom_logpmf(n_exit, n_src as u64, p_total);

    if !binom_total.is_finite() {
        log::debug!("density: total exits -inf: Binom({}, {}, {:.6e}), src_comp_idx={}",
            n_exit, n_src, p_total, src_local);
        return f64::NEG_INFINITY;
    }

    let mut log_p = binom_total;
    let n_competing = probs.len();
    let mut remaining = n_exit;
    let mut rate_remaining = total_rate;

    for (k, &(tr_idx, eff_rate)) in probs.iter().enumerate() {
        if k == n_competing - 1 {
            if flows[tr_idx] != remaining { return f64::NEG_INFINITY; }
        } else if remaining > 0 && rate_remaining > 0.0 {
            let p_split = (eff_rate / rate_remaining).clamp(BINOM_PROB_EPS, 1.0 - BINOM_PROB_EPS);
            log_p += binom_logpmf(flows[tr_idx], remaining, p_split);
            remaining -= flows[tr_idx];
            rate_remaining -= eff_rate;
        } else if flows[tr_idx] > 0 {
            return f64::NEG_INFINITY;
        }
    }

    log_p
}

/// Log transition density for one substep, mirroring step_one's
/// Euler-multinomial decomposition exactly.
///
/// Evaluates log p(flows | counts_before, params, gammas, t, dt).
///
/// This must use the same rate computation, source grouping,
/// and split ordering as step_one. If this function computes p_split
/// differently from how step_one drew the split, ancestor weights will
/// be wrong and the sampler will degenerate silently.
/// Axis-3 capability guard: PGAS and NUTS refuse models with correlated
/// `JointGamma` environmental noise processes because multiplying independent
/// marginal densities for correlated outputs targets the wrong posterior.
pub(crate) fn refuse_joint_gamma_in_pgas(model: &CompiledModel) -> Result<(), SimError> {
    if !model.has_joint_gamma {
        return Ok(());
    }
    let names = model.joint_gamma_names().join(", ");
    Err(SimError::Validation(format!(
        "PGAS does not support correlated joint environmental noise processes ({names}): \
         correlated gamma-sum multipliers do not factorize into independent marginal \
         densities for CSMC-AS / NUTS. Use `algorithm = pmmh` or `algorithm = if2` instead."
    )))
}

pub fn log_transition_density_substep(
    model: &CompiledModel,
    counts_before: &[i64],
    flows: &[u64],
    gammas: &[f64],
    determ_carry: &mut [f64],
    params: &[f64],
    t: f64,
    dt: f64,
    // Per-evaluation prologue staged at the PGAS sweep boundary (θ fixed across
    // the conditional filter). `None` ⇒ on-demand. Must have been staged from
    // these `params`, as in step_one.
    per_eval: Option<&[f64]>,
) -> Result<f64, SimError> {
    refuse_joint_gamma_in_pgas(model)?;
    let n_int = model.int_local_to_global.len();
    let n_tr = model.model.transitions.len();
    if model.has_deterministic_transitions && determ_carry.len() != n_tr {
        return Err(SimError::Validation(format!(
            "log_transition_density_substep: determ_carry length {} != {n_tr} transitions",
            determ_carry.len(),
        )));
    }

    // Set up evaluation context (same as step_one)
    let mut int_s = IntState::new(n_int);
    int_s.counts.copy_from_slice(counts_before);
    let real_s = RealState::new(model.real_local_to_global.len());

    let mut propensities = vec![0.0; n_tr];
    eval_propensities(model, &int_s, &real_s, params, t, dt, per_eval, &mut propensities)?;

    let ctx = EvalCtx {
        model, int_s: &int_s, real_s: &real_s, params, t, dt, projected: None, aux: None, int_float_override: None, per_eval,
    obs_flows: None, in_observation: false };

    // Per-transition: is it deterministic? What's its sigma_sq?
    let mut is_determ = vec![false; n_tr];
    let mut sigma_sq_by_tr: Vec<Option<f64>> = vec![None; n_tr];
    for (i, tr) in model.model.transitions.iter().enumerate() {
        match &tr.draw_method {
            ir::transition::DrawMethod::Deterministic => { is_determ[i] = true; }
            ir::transition::DrawMethod::Overdispersed { .. } => {
                sigma_sq_by_tr[i] = Some(eval_resolved(model.resolved.overdispersion[i].as_ref().unwrap(), &ctx));
            }
            _ => {}
        }
    }

    let n_drivers = model.n_noise_drivers;
    if gammas.len() < n_drivers {
        log::debug!(
            "log_transition_density_substep: record holds {} gamma multipliers \
             but model has {n_drivers} shared noise drivers — returning -inf.",
            gammas.len()
        );
        return Ok(f64::NEG_INFINITY);
    }

    let mut log_p = 0.0;
    let mut handled = vec![false; n_tr];
    let mut gamma_idx = n_drivers;

    // Source-grouped transitions (mirrors step_one's Euler-multinomial).
    // Stage 1: compute effective rates (gamma_idx advances here, same order as step_one).
    // Stage 2: Binomial total-exits + multinomial split densities.
    for &(src_local, ref group) in &model.source_groups {
        let n_src = counts_before[src_local].max(0);
        if n_src == 0 {
            for &tr_idx in group {
                if flows[tr_idx] > 0 { return Ok(f64::NEG_INFINITY); }
                handled[tr_idx] = true;
            }
            continue;
        }

        // A sole-exit deterministic source member is a point mass.
        // `step_one` advances its fractional carry via `deterministic_step_count`
        // (capped at `n_src`), so its density is 0 (log 1) iff the recorded flow
        // matches, else -inf. Mark it handled here (so it is not re-scored by the
        // ungrouped Poisson loop below, which lacks the n_src cap) and validate
        // the exact count. `compute_source_group_probs` skips deterministic
        // members (they never enter the competing-risk split); because a source
        // that mixes a deterministic exit with another exit is rejected upstream
        // (`CompiledModel::validate_deterministic_source_exits`), a
        // deterministic member here is always the group's only exit. No-op for
        // deterministic-free groups.
        for &tr_idx in group {
            if is_determ[tr_idx] {
                let rate = propensities[tr_idx];
                if rate <= RATE_EPSILON {
                    if flows[tr_idx] != 0 {
                        return Ok(f64::NEG_INFINITY);
                    }
                } else {
                    let (expected, next_carry) =
                        crate::chain_binomial::deterministic_step_count(
                            determ_carry[tr_idx], rate, dt, Some(n_src),
                        );
                    if flows[tr_idx] != expected {
                        return Ok(f64::NEG_INFINITY);
                    }
                    determ_carry[tr_idx] = next_carry;
                }
                handled[tr_idx] = true;
            }
        }

        let (probs, total_rate) = match compute_source_group_probs(
            group, flows, &propensities, &is_determ, &sigma_sq_by_tr,
            &model.transition_noise_driver,
            gammas, &mut gamma_idx, n_src,
        ) {
            Ok(r) => r,
            Err(neg_inf) => return Ok(neg_inf),
        };

        if total_rate <= RATE_EPSILON || probs.is_empty() {
            // Every competing exit has zero effective hazard this step (e.g.,
            // an overdispersed exit drew a gamma multiplier of 0), so any
            // non-zero flow on a non-deterministic member is impossible, and
            // all group members must be marked handled so they do not fall
            // through into the ungrouped inflow loop below.
            for &tr_idx in group {
                if !is_determ[tr_idx] && flows[tr_idx] > 0 {
                    return Ok(f64::NEG_INFINITY);
                }
                handled[tr_idx] = true;
            }
            continue;
        }

        let n_exit: u64 = probs.iter().map(|&(tr_idx, _)| flows[tr_idx]).sum();
        let density = exit_and_split_log_density(
            n_src, n_exit, total_rate, dt, &probs, flows, src_local,
        );
        if density == f64::NEG_INFINITY { return Ok(f64::NEG_INFINITY); }
        log_p += density;

        for &(tr_idx, _) in &probs { handled[tr_idx] = true; }
        // Also mark any low-rate/deterministic transitions in the group as handled.
        for &tr_idx in group { handled[tr_idx] = true; }
    }

    // The recorded gamma multipliers are bound positionally, in `step_one`'s
    // push order, and the walk above skips a whole source group when
    // `counts_before` has emptied it and skips a member whose rate has fallen
    // to zero, without advancing `gamma_idx`. Evaluating this record
    // against a state that skips differently (an ancestor-sampling candidate,
    // or the constant offset of a splice) silently pairs every later
    // overdispersed group with the wrong multiplier, because the read above
    // falls back to `1.0` past the end of the slice.
    //
    // A state that cannot consume exactly the recorded noise is not a state
    // that could have produced it, so the density is zero. This turns a silent
    // wrong number into a rejection — the ancestor is not selectable, and a
    // splice whose shift changes the term set is refused.
    if gamma_idx != gammas.len() {
        log::debug!(
            "log_transition_density_substep: state consumes {gamma_idx} gamma \
             multipliers but the record holds {} — returning -inf (the recorded \
             noise is not producible at this state).",
            gammas.len());
        return Ok(f64::NEG_INFINITY);
    }

    // Ungrouped / inflow transitions: Poisson density (or deterministic exact-count check).
    for (i, &rate) in propensities.iter().enumerate() {
        if handled[i] { continue; }
        if rate <= RATE_EPSILON {
            if is_determ[i] && flows[i] != 0 {
                return Ok(f64::NEG_INFINITY);
            }
            continue;
        }
        let mean = rate * dt;
        if is_determ[i] {
            let (expected, next_carry) =
                crate::chain_binomial::deterministic_step_count(determ_carry[i], rate, dt, None);
            if flows[i] != expected {
                return Ok(f64::NEG_INFINITY);
            }
            determ_carry[i] = next_carry;
        } else if let Some(d_idx) = model.transition_noise_driver[i] {
            let eff_mean = mean * gammas[d_idx];
            if !eff_mean.is_finite() || (eff_mean <= 0.0 && flows[i] > 0) {
                return Ok(f64::NEG_INFINITY);
            }
            log_p += poisson_logpmf(flows[i] as f64, eff_mean);
        } else {
            // Poisson density (or unshared overdispersed — approximate as Poisson
            // since ungrouped unshared overdispersed transitions are rare)
            log_p += poisson_logpmf(flows[i] as f64, mean);
        }
    }

    Ok(log_p)
}

/// Log-density of the gamma multipliers recorded at one substep, plus how many
/// of them this state consumes.
///
/// `log Gamma(g; dt/σ², σ²/dt)` for each recorded multiplier. Mean
/// `shape · scale = 1`, so the multiplier is constrained near 1 at high shape
/// (no overdispersion) and free to vary at low shape (high σ²).
///
/// **The term set is state-gated, which is why this is a function and not an
/// inlined loop.** A multiplier is scored only for a source group with
/// `n_src > 0` whose member has `rate > RATE_EPSILON` and is a non-deterministic
/// `overdispersed(...)` draw — every gate evaluated at `counts_before`. σ² itself
/// may not reference compartment state (a compile-time guard in
/// `compiled_model.rs` rejects that), so the σ² value is state-independent — but
/// the set of terms is not. A state offset that empties a source compartment, or
/// drives a rate to zero through a frequency-dependent force of infection, adds
/// or removes a real term of the target. Any consumer comparing two states must
/// therefore evaluate this at both, never assume it cancels.
///
/// The return value is the caller's desync check: `gammas` is bound
/// positionally in `step_one`'s push order, so a state that consumes a different
/// number has not reproduced the walk that recorded them.
///
/// σ² is evaluated at `counts_before`, mirroring the three sibling sites —
/// `step_one` (chain_binomial.rs), [`log_transition_density_substep`], and
/// `gamma_density_value_and_grad_substep` (pgas_grad.rs).
///
/// Each term is added to `acc` in turn rather than pre-summed and added once.
/// The gradient path folds them into its running energy the same way, and the
/// energy test in `tests/gradient_check_overdisp.rs` asserts the two agree
/// bit-exactly; pre-summing reassociates the additions and breaks that.
pub fn fold_gamma_multiplier_log_density_substep(
    model: &CompiledModel,
    counts_before: &[i64],
    gammas: &[f64],
    params: &[f64],
    t: f64,
    dt: f64,
    per_eval: Option<&[f64]>,
    acc: &mut f64,
) -> Result<usize, SimError> {
    refuse_joint_gamma_in_pgas(model)?;
    let n_drivers = model.n_noise_drivers;
    if gammas.is_empty() && n_drivers == 0 {
        return Ok(0);
    }
    if gammas.len() < n_drivers {
        // Force the caller's desync check (`consumed != gammas.len()`) to
        // reject a truncated record (including in `splice_log_ratio` where
        // `log_transition_density_substep` is skipped at `t == substep`).
        return Ok(n_drivers);
    }
    let n_tr = model.model.transitions.len();
    let mut int_s_local = IntState::new(model.int_local_to_global.len());
    int_s_local.counts.copy_from_slice(counts_before);
    let real_s_local = RealState::new(model.real_local_to_global.len());
    let ctx = EvalCtx {
        model, int_s: &int_s_local, real_s: &real_s_local,
        params, t, dt,
        projected: None, aux: None, int_float_override: None, per_eval,
    obs_flows: None, in_observation: false };
    // Independent shared noise drivers live in the fixed prefix
    // `gammas[0..n_drivers]`, scored once per driver regardless of how many
    // transitions consume them.
    for np in &model.noise_processes {
        if let crate::compiled_model::CompiledNoiseProcess::IndependentGamma {
            driver,
            sigma_sq: nd_sigma_sq,
            ..
        } = np
        {
            let sigma_sq = eval_resolved(nd_sigma_sq, &ctx);
            if sigma_sq > OVERDISP_SIGMA_SQ_FLOOR {
                *acc += crate::inference::obs_loglik::gamma_multiplier_log_density(
                    dt / sigma_sq, sigma_sq / dt, gammas[*driver]);
            }
        }
    }
    let mut consumed = n_drivers;
    if !model.has_unshared_overdispersion {
        return Ok(consumed);
    }
    let mut local_props = vec![0.0; n_tr];
    let _ = eval_propensities(model, &int_s_local, &real_s_local,
        params, ctx.t, dt, per_eval, &mut local_props);
    for &(src_local, ref group) in &model.source_groups {
        let n_src = counts_before[src_local].max(0);
        if n_src == 0 { continue; }
        for &tr_idx in group {
            let rate = local_props[tr_idx];
            if rate <= RATE_EPSILON { continue; }
            if let ir::transition::DrawMethod::Deterministic = model.model.transitions[tr_idx].draw_method {
                continue;
            }
            if let Some(ref resolved_od) = model.resolved.overdispersion[tr_idx] {
                let sigma_sq = eval_resolved(resolved_od, &ctx);
                if consumed < gammas.len() && sigma_sq > OVERDISP_SIGMA_SQ_FLOOR {
                    // Shared with the gradient path's energy via one helper so
                    // the two agree f64-exactly.
                    *acc += crate::inference::obs_loglik::gamma_multiplier_log_density(
                        dt / sigma_sq, sigma_sq / dt, gammas[consumed]);
                }
                consumed += 1;
            }
        }
    }
    Ok(consumed)
}

/// Complete-data log-likelihood: sum of transition densities + observation
/// densities over the full trajectory.
///
/// log p(y, X | θ) = log p(x₀ | θ)
///                 + Σ_s log p(x_s | x_{s-1}, θ, g_s)
///                 + Σ_k log p(y_k | project(x_{obs_k}), θ)
///
/// The initial-state density `log p(x₀ | θ)` comes from the laws the model
/// declares (`init { I ~ poisson(rate = I0) }`), through the shared seam
/// `CompiledModel::initial_state_logpdf`. It is zero for a deterministic
/// `init {}`. The term depends only on the declared laws, nothing inferred at
/// run time, so every chain of a fit carries the same target.
pub fn complete_data_loglik(
    model: &CompiledModel,
    trajectory: &PGASTrajectory,
    params: &[f64],
    _observations: &[Observation],
    dt: f64,
    obs_model: &super::multi_stream_obs::MultiStreamObsModel,
    obs_at_substep: &ObsAtSubstep,
) -> Result<LogLikComponents, SimError> {
    refuse_joint_gamma_in_pgas(model)?;
    let n_substeps = trajectory.substeps.len();
    let n_tr = model.model.transitions.len();
    // Stage the per-eval prologue once for this θ (`params` fixed for the whole
    // complete-data evaluation) and thread it into every per-substep
    // density/rate eval below. `None` ⇒ on-demand (LICM off / nothing
    // hoistable).
    let per_eval_scratch =
        crate::resolved_expr::stage_per_eval(model, params, model.model.simulation.t_start, dt);
    let per_eval = per_eval_scratch.as_deref();
    let mut transition_ll = 0.0;
    let mut observation_ll = 0.0;
    // The same observation terms, kept resolved by stream. Accumulated
    // alongside `observation_ll`, never in place of it: `observation_ll` is the
    // sum of the per-observation joint scores, and it is the value in `total`.
    let mut observation_per_stream = vec![0.0; obs_model.n_streams()];

    // `log p(x₀ | θ)` from the declared initial-state laws, through the same
    // seam the sampler and the gradient use, so the three cannot disagree about
    // which entries are random. CSMC free particles carry integer counts only
    // (the real reservoir is not advanced), so the real half is empty — a real
    // compartment already fails the chain-binomial inference capability check
    // before reaching here.
    let initial_state_ll =
        model.initial_state_logpdf(&trajectory.initial_counts, &[], params)?;

    // Invariant: `initial_counts` is x₀ and `substeps[0].counts_before` is
    // its image under the origin batch — a deterministic map, so it adds no
    // density term (`refuse_unscored_parameters` refuses an estimated
    // parameter inside it). A producer
    // that conflated the two (scored x₀ but stepped from x₀ itself, or the
    // reverse) would score transitions from a state it never used.
    if cfg!(debug_assertions) {
        if let Some(first) = trajectory.substeps.first() {
            let grid: Vec<(f64, f64)> =
                trajectory.substeps.iter().map(|r| (r.t0, r.dt_substep)).collect();
            if let Ok(plan) = pgas_effect_plan(model, params, dt, &grid) {
                let mut image = trajectory.initial_counts.clone();
                if apply_origin_to_counts(model, &plan, &mut image, params, dt).is_ok() {
                    debug_assert_eq!(
                        image, first.counts_before,
                        "complete_data_loglik: substeps[0].counts_before is not the origin \
                         batch's image of initial_counts"
                    );
                }
            }
        }
    }

    if !initial_state_ll.is_finite() {
        log::debug!("complete_data_loglik: -inf initial-state density ({initial_state_ll:.1})");
        return Ok(LogLikComponents {
            total: f64::NEG_INFINITY,
            transition: 0.0,
            observation: 0.0,
            observation_per_stream,
            initial_state: initial_state_ll,
        });
    }

    // Cumulative flows since last observation (per-transition tally), and the
    // per-Interval-stream persistent `acc` bin, folded once per observation
    // interval and reset per-stream.
    let mut cum_flows = vec![0u64; n_tr];
    let mut acc = vec![0u64; obs_model.n_interval_streams()];
    let mut determ_carry = model.initial_determ_carry();
    let t_start = model.model.simulation.t_start;
    // Tiling invariant (debug): the realized (t0, dt_substep) records partition
    // the run contiguously, each duration in (0, dt]. The consumers read time
    // from these records. It is a range and not `rec.dt_substep == dt` because
    // a shortened exact substep is shorter than `dt` by design. `dt` is the
    // nominal step (the upper bound). Contiguity catches a producer that
    // mispopulates a record.
    let mut prev_end = t_start;

    // An observation at t_start is scored on the post-origin state — the
    // substep-0 pre-state — over an empty interval, before any transition,
    // exactly as the bootstrap filter scores it.
    if let Some(obs_idx) = obs_at_substep.at_origin() {
        let counts = post_origin_counts(model, trajectory, params, dt)?;
        obs_model.fold_into_acc(&cum_flows, &mut acc);
        let per_stream = obs_model.log_likelihood_per_stream_from_flows_and_counts(
            &acc, &counts, obs_idx, params);
        let obs_ll: f64 = per_stream.iter().sum();
        observation_ll += obs_ll;
        for (dst, src) in observation_per_stream.iter_mut().zip(per_stream.iter()) {
            *dst += *src;
        }
        if !(initial_state_ll + observation_ll).is_finite() {
            log::debug!("complete_data_loglik: -inf at the t_start observation");
            return Ok(LogLikComponents {
                total: f64::NEG_INFINITY,
                transition: 0.0,
                observation: observation_ll,
                observation_per_stream,
                initial_state: initial_state_ll,
            });
        }
        obs_model.reset_due_acc(obs_idx, &mut acc);
    }

    for s in 0..n_substeps {
        let rec = &trajectory.substeps[s];
        if cfg!(debug_assertions) {
            debug_assert!(rec.dt_substep > 0.0 && rec.dt_substep <= dt + 1e-9,
                "substep {s}: dt_substep {} not in (0, dt={dt}]", rec.dt_substep);
            debug_assert!((rec.t0 - prev_end).abs() < 1e-9,
                "substep {s}: t0 {} not contiguous with previous end {prev_end}", rec.t0);
            prev_end = rec.t0 + rec.dt_substep;
        }
        let t = rec.t0;
        let dt_s = rec.dt_substep;
        // Use the pre-step snapshot stored in the record — this is the
        // exact state step_one evaluated propensities from.
        let counts_before = &rec.counts_before;

        // Transition density
        let td = log_transition_density_substep(
            model, counts_before, &rec.flows, &rec.gammas, &mut determ_carry,
            params, t, dt_s, per_eval,
        )?;
        if !td.is_finite() {
            log::debug!("complete_data_loglik: -inf transition density at substep {} (t={:.1})", s, t);
            return Ok(LogLikComponents {
                total: f64::NEG_INFINITY,
                transition: transition_ll + td,
                observation: observation_ll,
                observation_per_stream,
                initial_state: initial_state_ll,
            });
        }
        transition_ll += td;

        // Gamma multiplier density for each multiplier recorded at this substep
        // — a state-gated term set, so it goes through the one shared walk every
        // consumer uses (see `fold_gamma_multiplier_log_density_substep`).
        let gamma_consumed = fold_gamma_multiplier_log_density_substep(
            model, &rec.counts_before, &rec.gammas, params, t, dt_s, per_eval,
            &mut transition_ll,
        )?;
        if (!rec.gammas.is_empty() || model.n_noise_drivers > 0)
            && gamma_consumed != rec.gammas.len()
        {
            // Unreachable via `td` above, which refuses a state that cannot
            // consume the record. Kept as the divergence detector between that
            // walk and this one.
            crate::run_notes::record(crate::run_notes::RunNote::GammaIndexMismatch {
                substep: s, tracked: gamma_consumed, recorded: rec.gammas.len(),
            });
        }

        // Accumulate flows
        for (i, &f) in rec.flows.iter().enumerate() {
            cum_flows[i] += f;
        }

        // Observation density — joint across all streams. Snapshot
        // projections read post-step state (after step_one fired any
        // scheduled intervention at t+dt).
        if let Some(&obs_idx) = obs_at_substep.get(&s) {
            // Fold: close this interval's per-transition `cum_flows` into each
            // Interval stream's persistent `acc` bin before scoring; score reads
            // the per-stream `acc`.
            obs_model.fold_into_acc(&cum_flows, &mut acc);
            // Score once, per stream, and sum. `log_likelihood_from_flows_and_counts`
            // is `log_likelihood_per_stream_from_flows_and_counts(..).iter().sum()`
            // (`multi_stream_obs.rs`) — same `score_streams` walk, same order — so
            // taking the vector and summing it here is the identical fold over the
            // identical values, not a second evaluation.
            let per_stream = obs_model.log_likelihood_per_stream_from_flows_and_counts(
                &acc, &rec.counts_after, obs_idx, params);
            let obs_ll: f64 = per_stream.iter().sum();
            if !obs_ll.is_finite() {
                log::debug!("complete_data_loglik: obs density -inf at substep {} (obs_idx={})", s, obs_idx);
            }
            observation_ll += obs_ll;
            for (dst, src) in observation_per_stream.iter_mut().zip(per_stream.iter()) {
                *dst += *src;
            }
            let total = initial_state_ll + transition_ll + observation_ll;
            if !total.is_finite() {
                log::debug!("complete_data_loglik: -inf after obs at substep {} (cumulative)", s);
                return Ok(LogLikComponents {
                    total: f64::NEG_INFINITY,
                    transition: transition_ll,
                    observation: observation_ll,
                    observation_per_stream,
                    initial_state: initial_state_ll,
                });
            }
            // `cum_flows` blanket-zeroed; the `acc` bins reset per stream, only
            // for the Interval streams scheduled at this union index.
            cum_flows.fill(0);
            obs_model.reset_due_acc(obs_idx, &mut acc);
        }
    }

    Ok(LogLikComponents {
        total: initial_state_ll + transition_ll + observation_ll,
        transition: transition_ll,
        observation: observation_ll,
        observation_per_stream,
        initial_state: initial_state_ll,
    })
}

/// Turn a **candidate** θ's complete-data likelihood outcome into the score the
/// MH ratio consumes.
///
/// [`complete_data_loglik`] already returns `Ok(−∞)` for the ordinary "this θ
/// cannot explain this trajectory / these data" outcomes. It returns `Err` when
/// an evaluation it makes fails at that θ: the rate evaluation in
/// `log_transition_density_substep` (`eval_propensities`, which raises
/// `NonFiniteParameter`, `NumericalCollapse`, `TableLookup` and
/// `NegativePropensity`), the initial-state law's arguments
/// (`CompiledModel::initial_state_logpdf`), or, for an observation at
/// `t_start`, the origin batch (`post_origin_counts`). The rate-evaluation
/// errors are θ-dependent: the same expressions evaluated cleanly at the
/// chain's *current* θ, which is why the sweep is running at all. Propagating
/// one out of `run_pgas` would turn a single bad proposal into a dead chain —
/// and, via the CLI's `collect::<Result<…>>()?` over the per-chain rayon loop
/// (`cli/src/fit/pgas.rs`), a dead fit.
///
/// The discriminator is [`SimError::is_structural`] — the same one every other
/// whole-θ evaluation boundary in `cli` uses (`fit/pmmh.rs`, `fit/runner.rs`,
/// `fit/dt_check.rs`), and the same verdict the sibling NUTS
/// branch in [`run_pgas`] applies to a failed gradient evaluation. A structural
/// failure (`Validation`, `Unknown*`, `ConfigMismatch`, …) is one the caller
/// must stop on: laundered into a rejection, it would leave a meaningless fit
/// looking successful.
///
/// `is_per_particle_recoverable()` would be the wrong discriminator here. It
/// answers the *per-particle* question — can a death mask absorb this inside
/// one filter call ([`super::degeneracy::DeathMask`]) — and is strictly
/// narrower: it would leave `NegativePropensity` killing the chain at a
/// proposed θ, contradicting its own documented classification ("θ-dependent
/// runtime conditions … reject this θ as −∞") and making PGAS disagree with
/// PMMH about the very same θ. Every per-particle-recoverable variant is
/// non-structural (pinned by `recoverable_errors_are_never_structural` in
/// `error.rs`), so every error that discriminator would reject is rejected
/// here too.
fn theta_proposal_score(outcome: Result<LogLikComponents, SimError>) -> Result<f64, SimError> {
    match outcome {
        Ok(components) => Ok(components.total),
        Err(e) if e.is_structural() => Err(e),
        Err(e) => {
            // Not silent: the `NonFiniteParameter` diagnostic itself promises
            // "the chain rejects this proposal and continues; if you see
            // thousands of these warnings …", so the rejections have to be
            // observable somewhere.
            log::debug!("pgas: rejecting proposed θ — likelihood evaluation failed: {e}");
            Ok(f64::NEG_INFINITY)
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// Forward simulation (initial trajectory)
// ═══════════════════════════════════════════════════════════════════

/// Fill `out` with the effects due at the end of producer substep `s`: the
/// plan's batch for step `k = s + 1` of the run's grid, split by kind (events
/// at PROPOSE, interventions at INTERVENE) via
/// [`crate::effects::split_due_batch`]. The plan is a Grid plan
/// ([`pgas_effect_plan`]); `step_one` then applies `out`. One function for the
/// four producers — the reference walk, the CSMC sweep, `SpliceGuard` and the
/// initialization filter — so they cannot fire differently.
pub(crate) fn fill_producer_batch(
    model: &CompiledModel,
    plan: &crate::effect_plan::EffectPlan,
    s: usize,
    out: &mut crate::schedule::EffectBatch,
) {
    crate::effects::split_due_batch(model, plan.batch_ending_substep(s as u64), out);
}

/// The effect plan a PGAS run fires by: chain-binomial is discrete-time, so the
/// plan is on the Grid clock, over the model's declared window
/// `[t_start, simulation.t_end]` — the plan `simulate` builds, so the data never
/// move an effect. Built once per run:
/// [`refuse_unscored_parameters`](crate::inference::pgas_unscored::refuse_unscored_parameters), called
/// by [`run_pgas`], rules out an estimated parameter in any schedule, so the
/// fire steps do not move with θ.
///
/// The producers fire the plan's step `k = s + 1` at the end of substep `s`
/// ([`fill_producer_batch`]), which is right only when substep `s` is the grid's
/// step `s + 1`: `t0 = t_start + s·dt`, full `dt`. Exact obs-alignment re-tiles
/// the substeps at an off-grid observation and breaks that, so an effect-bearing
/// model on such a grid is refused here, for every producer at once. (The CLI
/// runs PGAS only under `StepPolicy::Snap`, and refuses data whose period
/// boundaries lie off its grid: `cli/src/fit/runner.rs`,
/// `refuse_periods_off_the_grid`.)
pub fn pgas_effect_plan(
    model: &CompiledModel,
    params: &[f64],
    dt: f64,
    grid: &[(f64, f64)],
) -> Result<crate::effect_plan::EffectPlan, SimError> {
    let t_start = model.model.simulation.t_start;
    let t_end = model.model.simulation.t_end;
    let plan = crate::effect_plan::EffectPlan::build(
        model,
        params,
        t_start,
        t_end,
        crate::effect_plan::FireClock::Grid { dt },
        crate::effect_plan::Origin::Init,
    )?;
    let tol = crate::schedule::GRID_TOL * dt;
    let on_grid = grid.iter().enumerate().all(|(s, &(t0, h))| {
        (t0 - (t_start + s as f64 * dt)).abs() <= tol && (h - dt).abs() <= tol
    });
    if !plan.is_empty() && !on_grid {
        return Err(SimError::Validation(
            "pgas: scheduled effects (interventions or events) need the substeps on the dt \
             grid, and exact obs-alignment re-tiles them at an off-grid observation. Use \
             the snap step policy (`StepPolicy::Snap`), or place the observations on the \
             dt grid."
                .into(),
        ));
    }
    Ok(plan)
}

/// The post-origin state of a trajectory — where an observation at `t_start`
/// is scored: its substep-0 pre-state, or, for a trajectory with no substep (a
/// run whose only observation is at `t_start`), the origin image of its x₀.
pub(crate) fn post_origin_counts(
    model: &CompiledModel,
    trajectory: &PGASTrajectory,
    params: &[f64],
    dt: f64,
) -> Result<Vec<i64>, SimError> {
    if let Some(first) = trajectory.substeps.first() {
        return Ok(first.counts_before.clone());
    }
    let plan = pgas_effect_plan(model, params, dt, &[])?;
    let mut counts = trajectory.initial_counts.clone();
    apply_origin_to_counts(model, &plan, &mut counts, params, dt)?;
    Ok(counts)
}

/// Apply the plan's origin batch to one particle's starting counts `x0`,
/// returning the substep-0 pre-state. The deterministic map between the state
/// the `init {}` law scores (`initial_counts`) and `substeps[0].counts_before`;
/// identity when the batch is empty.
pub(crate) fn apply_origin_to_counts(
    model: &CompiledModel,
    plan: &crate::effect_plan::EffectPlan,
    counts: &mut [i64],
    params: &[f64],
    dt: f64,
) -> Result<(), SimError> {
    if plan.at_origin().is_empty() {
        return Ok(());
    }
    let mut int_s = crate::state::IntState::from_vec(counts.to_vec());
    let mut real = crate::state::RealState::new(model.real_local_to_global.len());
    crate::effects::apply_origin_batch_discrete(
        model, plan, &mut int_s, &mut real, params, model.model.simulation.t_start, dt,
        model.balance.as_ref(),
    )?;
    counts.copy_from_slice(&int_s.counts);
    Ok(())
}

/// Simulate a forward trajectory recording per-substep detail, on the uniform
/// `dt` grid over `[t_start, t_end]`. Used to initialize the reference trajectory
/// for snap-aligned PGAS and by the gradient/density gates. Thin wrapper over
/// [`simulate_reference_on_grid`] with the uniform grid (`t0 = t_start + s·dt`,
/// `dt_substep = dt`).
pub fn simulate_reference(
    model: &CompiledModel,
    params: &[f64],
    t_end: f64,
    dt: f64,
    rng: &mut StatefulRng,
) -> Result<PGASTrajectory, SimError> {
    let t_start = model.model.simulation.t_start;
    let n_substeps = crate::time::interval_steps(t_start, t_end, dt);
    let grid: Vec<(f64, f64)> = (0..n_substeps).map(|s| (t_start + s as f64 * dt, dt)).collect();
    let plan = pgas_effect_plan(model, params, dt, &grid)?;
    simulate_reference_on_grid(model, params, dt, &grid, &plan, rng)
}

/// Simulate a forward reference trajectory over an explicit substep grid
/// (`(t0, dt_substep)` per substep, from [`build_substep_grid`]). Each substep
/// freezes propensities at `t0` and advances by `dt_substep`; the realized times
/// are recorded so the density consumers (and CSMC free particles, via the
/// reference) tile against the same grid. `dt` is the nominal step (amount
/// evaluation at the origin); `plan` is the run's [`pgas_effect_plan`].
///
/// `initial_counts` is x₀, the state the `init {}` law scores; the plan's
/// origin batch maps it to `substeps[0].counts_before`. The two are
/// distinct whenever an effect fires at t_start.
pub fn simulate_reference_on_grid(
    model: &CompiledModel,
    params: &[f64],
    dt: f64,
    grid: &[(f64, f64)],
    plan: &crate::effect_plan::EffectPlan,
    rng: &mut StatefulRng,
) -> Result<PGASTrajectory, SimError> {
    // A reference trajectory is one realization of the process, so its x₀ is a
    // draw from the same stream the substep loop below consumes — not the mean.
    // For a deterministic `init {}` nothing is consumed.
    let (init_int, _) = model.initial_state_draw(params, rng)?;
    let n_tr = model.model.transitions.len();

    // Stage per-eval prologue once for this θ (`params` fixed for the whole
    // reference walk) and thread it into every substep's rate eval.
    let staged_eval =
        crate::resolved_expr::stage_eval(model, params, model.model.simulation.t_start, dt)?;
    let staged = staged_eval.as_ref();
    let per_eval = staged.and_then(|s| s.bindings());

    // The effects at t_start act on x₀ before the first substep.
    let mut counts = init_int.counts.clone();
    apply_origin_to_counts(model, plan, &mut counts, params, dt)?;
    let mut scratch = StepScratch::new(model);
    let mut substeps = Vec::with_capacity(grid.len());
    // Known limitation (docs/dev/incidents/2026-06-07-chain-binomial-stale-
    // real-state.md, §inference scope): PGAS tracks integer counts only — it
    // does not advance the real reservoir (no RK4 step here). We pass a zeroed
    // RealState so rates that couple to a real compartment see 0. For real-free
    // models (n_real == 0) this is empty.
    let mut real = crate::state::RealState::new(model.real_local_to_global.len());
    let mut determ_carry = model.initial_determ_carry();

    for (s, &(t0, dt_s)) in grid.iter().enumerate() {
        let mut flows = vec![0u64; n_tr];
        scratch.gamma_used.clear();

        let counts_before = counts.clone();
        let mut carry_before = if cfg!(debug_assertions) {
            determ_carry.clone()
        } else {
            Vec::new()
        };
        // Populate the due batch step_one applies: the plan's batch for step s + 1.
        fill_producer_batch(model, plan, s, &mut scratch.effect_batch);
        step_one(model, &mut counts, &mut flows, &mut determ_carry, &mut real, params, t0, dt_s, staged, rng, &mut scratch)?;

        // Verify: density evaluation of this record won't produce k > n.
        // This catches state/flow mismatches before they cause -inf later.
        if cfg!(debug_assertions) {
            let verify_td = log_transition_density_substep(
                model, &counts_before, &flows, &scratch.gamma_used, &mut carry_before,
                params, t0, dt_s, per_eval,
            );
            if let Ok(td) = verify_td {
                debug_assert!(td.is_finite(),
                    "simulate_reference: density is -inf at substep {} (t={:.3}, dt={:.3}) \
                     despite matching state. counts_before={:?}, flows={:?}",
                    s, t0, dt_s, &counts_before, &flows);
            }
        }

        substeps.push(SubstepRecord {
            counts_before,
            counts_after: counts.clone(),
            flows,
            gammas: scratch.gamma_used.clone(),
            t0,
            dt_substep: dt_s,
        });
    }

    Ok(PGASTrajectory {
        initial_counts: init_int.counts,
        substeps,
    })
}

// ═══════════════════════════════════════════════════════════════════
// Conditional SMC with Ancestor Sampling (CSMC-AS)
// ═══════════════════════════════════════════════════════════════════

/// Whether the reference trajectory's remaining substeps survive a constant
/// compartment offset — the shape every ancestor-sampling splice takes.
///
/// **Why a splice is an offset.** Ancestor sampling replaces the reference
/// particle's prefix with candidate `j`'s while keeping the reference's own
/// noise — its recorded per-transition `flows` and `gammas` — for substeps
/// `s..T`. camdl's chain-binomial step is `counts_after = counts_before + A·u`
/// (`A` the stoichiometry, `u` the realized flows), so holding `u` fixed and
/// starting from `x_{s-1}^j` instead of the reference's own `x'_{s-1}` shifts
/// every subsequent recorded state by the single constant vector
///
/// ```text
///   Δ_j = x_{s-1}^j − x'_{s-1}.
/// ```
///
/// No dynamics are re-simulated: the recorded per-substep net delta is reused
/// verbatim, and `Δ_j` rides through it unchanged.
///
/// **Why the offset needs screening.** The recorded flows were drawn from the
/// reference's own states, so at `x'_{t-1} + Δ_j` they can be impossible — a
/// source group whose exits now exceed its (shrunken) occupancy is a
/// `Binom(k; n, p)` with `k > n`, density exactly zero. Selecting such an
/// ancestor would return a trajectory outside the target's support. This guard
/// answers "is `Δ` admissible from substep `s` onward?" in `O(n_compartments)`
/// after one backward pass over the reference, so every candidate can be
/// screened at every substep.
///
/// **What it does not certify.** The offset argument assumes the substep's net
/// state change is independent of the state it starts from. That holds for the
/// transition draws (the flows are given) but not for `events {}`, scheduled
/// compartment interventions, or a `balance {}` constraint, all of which
/// recompute counts from the state. Substeps at or after any scheduled effect
/// are therefore refused outright, and under `balance` a population-changing
/// offset is refused; the exact per-substep verification lives in
/// [`splice_log_ratio`].
pub struct SpliceGuard {
    n_comp: usize,
    /// Flat `[s * n_comp + i]`: the minimum over substeps `t ≥ s` of how far
    /// compartment `i` may be shifted down before some recorded flow becomes
    /// impossible or some recorded count goes negative. A splice at `s` with
    /// offset `Δ` clears this test iff `Δ[i] + headroom[s][i] ≥ 0` for all `i`.
    headroom: Vec<i64>,
    /// `true` at `s` when some event or scheduled intervention fires at a
    /// substep `t ≥ s` — where the constant-offset argument does not hold.
    effect_at_or_after: Vec<bool>,
    /// The model rewrites one compartment from a `balance {}` expression every
    /// substep. A canonical `N − Σ others` balance transports a constant offset
    /// only when the offset conserves total population.
    has_balance: bool,
}

impl SpliceGuard {
    /// One backward pass over the reference trajectory. `plan` is the same
    /// effect plan the producers fire by, read through the same
    /// `fill_producer_batch`, so "does an effect fire at substep `t`" gets the
    /// answer the producers act on. The origin batch
    /// fires before substep 0, so every recorded state — and every offset a
    /// splice tests — is a post-origin state; `initial_counts` is never shifted.
    pub fn from_reference(
        model: &CompiledModel,
        reference: &PGASTrajectory,
        plan: &crate::effect_plan::EffectPlan,
    ) -> Self {
        let n_comp = model.int_local_to_global.len();
        let n_substeps = reference.substeps.len();

        let mut effect_at_or_after = vec![false; n_substeps];
        let mut batch = crate::schedule::EffectBatch::default();
        for (s, slot) in effect_at_or_after.iter_mut().enumerate() {
            fill_producer_batch(model, plan, s, &mut batch);
            *slot = !batch.is_empty();
        }
        for s in (0..n_substeps.saturating_sub(1)).rev() {
            effect_at_or_after[s] = effect_at_or_after[s] || effect_at_or_after[s + 1];
        }

        let mut headroom = vec![0i64; n_substeps * n_comp];
        let mut running = vec![i64::MAX; n_comp];
        for s in (0..n_substeps).rev() {
            let rec = &reference.substeps[s];
            // A source group's recorded exits must still fit in its occupancy
            // after the shift: `n_exit ≤ n_src + Δ[src]`.
            for &(src_local, ref group) in &model.source_groups {
                let exits: i64 = group.iter().map(|&tr| rec.flows[tr] as i64).sum();
                running[src_local] =
                    running[src_local].min(rec.counts_before[src_local] - exits);
            }
            // Every recorded count must stay non-negative after the shift.
            for i in 0..n_comp {
                running[i] = running[i].min(rec.counts_before[i]).min(rec.counts_after[i]);
            }
            headroom[s * n_comp..(s + 1) * n_comp].copy_from_slice(&running);
        }

        SpliceGuard {
            n_comp,
            headroom,
            effect_at_or_after,
            has_balance: model.balance.is_some(),
        }
    }

    /// Is splicing the reference's suffix from `substep` onto a prefix whose
    /// end-state differs from the reference's by `offset` admissible?
    ///
    /// A zero offset is the reference keeping its own ancestry — always
    /// admissible, and the fallback whenever nothing else is.
    pub fn offset_is_admissible(&self, substep: usize, offset: &[i64]) -> bool {
        if offset.iter().all(|&d| d == 0) {
            return true;
        }
        if self.effect_at_or_after[substep] {
            return false;
        }
        if self.has_balance && offset.iter().sum::<i64>() != 0 {
            return false;
        }
        let base = substep * self.n_comp;
        (0..self.n_comp).all(|i| offset[i].saturating_add(self.headroom[base + i]) >= 0)
    }

    /// Give every candidate whose splice is inadmissible a `−∞` weight, so the
    /// categorical draw cannot select a trajectory outside the target's
    /// support. `ref_recorded_before` is the reference trajectory's own
    /// recorded pre-state at this substep — the anchor the offset is measured
    /// against, not the reference slot's realized state (which already carries
    /// the offset of an earlier accepted splice).
    ///
    /// `j_ref` is skipped: keeping the current ancestry is the identity move,
    /// and its offset was screened when it was accepted — over a suffix that
    /// starts earlier, so its headroom bound is the tighter one.
    pub fn mask_inadmissible(
        &self,
        ancestor_log_w: &mut [f64],
        substep: usize,
        candidate_states: &[Vec<i64>],
        ref_recorded_before: &[i64],
        j_ref: usize,
    ) {
        let mut offset = vec![0i64; self.n_comp];
        for (j, slot) in ancestor_log_w.iter_mut().enumerate() {
            if j == j_ref || !slot.is_finite() {
                continue;
            }
            for i in 0..self.n_comp {
                offset[i] = candidate_states[j][i] - ref_recorded_before[i];
            }
            if !self.offset_is_admissible(substep, &offset) {
                *slot = f64::NEG_INFINITY;
            }
        }
    }
}

/// The reference trajectory's own per-substep log-densities — the baseline the
/// ancestor-sampling accept/reject ratio is centred on.
///
/// Centring matters numerically, not mathematically: the ratio subtracts two
/// suffix sums of `T − s` terms each, and differencing them term-by-term
/// against a common baseline keeps the answer in single-digit magnitudes
/// instead of cancelling two large negatives. The baseline cancels exactly, so
/// any finite common reference would do; the reference's own densities are the
/// natural choice because they make the "keep the current ancestry" branch
/// evaluate to zero without any arithmetic at all.
///
/// `pub` alongside [`splice_log_ratio`] so the accept/reject ratio — the
/// quantity the kernel's invariance hinges on — is testable against
/// [`complete_data_loglik`] in isolation, the same reason
/// [`fill_ancestor_log_weights`] is public.
pub struct ReferenceBaseline {
    /// `log f_θ(u'_t | x'_{t-1})` at each substep `t`.
    td: Vec<f64>,
    /// The gamma-multiplier log-density at each substep. Scored explicitly, not
    /// cancelled: σ² is state-independent but the set of multipliers a state
    /// consumes is not, so a splice's offset can add or remove a term.
    gamma: Vec<f64>,
    /// `log g_θ(y_t | ·)` at each substep an observation is due, `0.0`
    /// elsewhere. Accumulated over the reference's own flow bins, exactly as
    /// [`complete_data_loglik`] does.
    obs_ll: Vec<f64>,
    /// Per-transition flow accumulation entering each substep — the prefix of
    /// the interval bin that is still open at that point.
    ///
    /// [`splice_log_ratio`]'s zero-offset short-circuit is valid only if the
    /// candidate's whole walk would reproduce this baseline term for term. At
    /// `Δ = 0` the transition and gamma terms do so by construction, but the
    /// observation closing a straddled bin does not: it scores
    /// `acc_seed + flows`, so a candidate carrying a different partial bin
    /// gets a different total. These are what the seeds must match for the
    /// short-circuit to be sound.
    cum_at: Vec<Vec<u64>>,
    /// Per-interval-stream accumulator entering each substep. Companion to
    /// [`Self::cum_at`]; see there.
    acc_at: Vec<Vec<u64>>,
    /// Per-transition deterministic fractional carry entering each substep
    /// (empty inner vectors when the model has no `@ deterministic(...)`
    /// transitions). Companion to [`Self::cum_at`] and [`Self::acc_at`].
    carry_at: Vec<Vec<f64>>,
}

impl ReferenceBaseline {
    /// What the reference charged for the observation due at substep `t`
    /// (`0.0` where none is due). Read-only accessor so a test can name the
    /// term a splice's observation delta is measured against.
    pub fn obs_ll_at(&self, t: usize) -> f64 {
        self.obs_ll[t]
    }
}

/// One forward pass over the reference trajectory, mirroring
/// [`complete_data_loglik`]'s fold/score/reset lifecycle so the baseline and
/// the spliced walk are the same computation on different states.
///
/// The gamma-multiplier density is scored here rather than cancelled. σ² may not
/// reference compartment state, but the set of multipliers a state consumes is
/// gated on that state (`n_src > 0`, `rate > RATE_EPSILON`), so an offset can add
/// or remove a term — see [`fold_gamma_multiplier_log_density_substep`].
pub fn reference_baseline(
    model: &CompiledModel,
    reference: &PGASTrajectory,
    params: &[f64],
    obs_model: &super::multi_stream_obs::MultiStreamObsModel,
    obs_at_substep: &ObsAtSubstep,
    per_eval: Option<&[f64]>,
) -> Result<ReferenceBaseline, SimError> {
    let n_substeps = reference.substeps.len();
    let n_tr = model.model.transitions.len();
    let mut td = vec![0.0; n_substeps];
    let mut gamma = vec![0.0; n_substeps];
    let mut obs_ll = vec![0.0; n_substeps];
    let mut cum_flows = vec![0u64; n_tr];
    let mut acc = vec![0u64; obs_model.n_interval_streams()];
    let mut determ_carry = model.initial_determ_carry();

    let mut cum_at = Vec::with_capacity(n_substeps);
    let mut acc_at = Vec::with_capacity(n_substeps);
    let mut carry_at = Vec::with_capacity(n_substeps);

    for (t, rec) in reference.substeps.iter().enumerate() {
        // Entering `t`: the state a splice at `t` must match to be a no-op.
        cum_at.push(cum_flows.clone());
        acc_at.push(acc.clone());
        carry_at.push(determ_carry.clone());

        td[t] = log_transition_density_substep(
            model, &rec.counts_before, &rec.flows, &rec.gammas, &mut determ_carry, params,
            rec.t0, rec.dt_substep, per_eval,
        )?;
        fold_gamma_multiplier_log_density_substep(
            model, &rec.counts_before, &rec.gammas, params,
            rec.t0, rec.dt_substep, per_eval, &mut gamma[t],
        )?;
        for (i, &f) in rec.flows.iter().enumerate() {
            cum_flows[i] += f;
        }
        if let Some(&obs_idx) = obs_at_substep.get(&t) {
            obs_model.fold_into_acc(&cum_flows, &mut acc);
            obs_ll[t] = obs_model.log_likelihood_from_flows_and_counts(
                &acc, &rec.counts_after, obs_idx, params);
            cum_flows.fill(0);
            obs_model.reset_due_acc(obs_idx, &mut acc);
        }
    }
    Ok(ReferenceBaseline { td, gamma, obs_ll, cum_at, acc_at, carry_at })
}

/// `log S_j − log S_ref` for a candidate ancestor whose splice shifts the
/// reference's remaining trajectory by the constant `offset`.
///
/// # The ratio this feeds, and what cancels
///
/// Lindsten, Jordan & Schön (2014), JMLR 15:2145–2184. The exact
/// ancestor-sampling weight for a non-Markovian model is their Eq. (3),
///
/// ```text
///   w̃^j_{s-1|T} = w^j_{s-1} · γ_T((x^j_{1:s-1}, x'_{s:T})) / γ_{s-1}(x^j_{1:s-1}),
/// ```
///
/// whose ratio expands (their Eq. 22) to the full remaining path,
///
/// ```text
///   γ_T/γ_{s-1} = Π_{t=s}^{T} g_θ(y_t | x_{1:t}) f_θ(x_t | x_{1:t-1}).
/// ```
///
/// camdl is non-Markovian in exactly this sense. The reference's suffix is a
/// sequence of realized integer flows, not of states; grafting it onto
/// candidate `j` shifts every subsequent state by `Δ_j`, and the chain-binomial
/// flow density `f_θ(u'_t | x_{t-1})` depends on the state it was drawn from.
/// So the suffix does not cancel across candidates, and Eq. (17) — the
/// Markovian collapse to `w^j_{s-1} f_θ(x'_s | x^j_{s-1})` that `csmc_as` draws
/// from — is a proposal, not the target. (Contrast a model whose innovations
/// are state-independent: there the suffix factors are common to all `j` and
/// Eq. (17) is exact.)
///
/// LJS §6.1 sanctions the remedy directly: use the cheap distribution as an MH
/// proposal and let Eq. (21),
///
/// ```text
///   1 ∧ [ w̃^{i'}_{s-1|T} q(N | i') ] / [ w̃^N_{s-1|T} q(i' | N) ],
/// ```
///
/// carry the correction — "The MH accept/reject decision will then compensate
/// for the approximation error caused by the truncation" (§6.2, p. 2166,
/// describing precisely this pairing, at their stated `O(NTℓ + T²)` cost).
///
/// The proposal here is the *independence* kernel `q(· | i) = ρ̂(·)`, the
/// normalized Eq.-(17) weights `csmc_as` already computes (screened by
/// [`SpliceGuard`]). Writing `w̃^j_full = w̃^j_prop · S_j` with
///
/// ```text
///   S_j = Π_{t>s} f_θ(u'_t | x'_{t-1} + Δ_j)
///       · Π_{t≥s} f_γ(g'_t | x'_{t-1} + Δ_j)
///       · Π_{obs t ≥ s} g_θ(y_t | ·(Δ_j)),
/// ```
///
/// Eq. (21) collapses to `α = S_{i'} / S_N`:
///
/// - **`w^j_{s-1}` cancels** — the incoming importance weight appears in both
///   `w̃^j_full` and `w̃^j_prop` for the same `j`.
/// - **The substep-`s` transition factor `f_θ(u'_s | x^j_{s-1})` cancels** —
///   likewise. This is why the transition sum below starts at `t = s+1`.
/// - **The normalizers of `ρ̂` cancel**, which is what an independence proposal
///   buys; nothing here needs `Σ_l w̃^l`.
/// - **Nothing else cancels.** Every transition factor from `s+1` to `T`
///   survives, as does every observation term from `s` on (the proposal carries
///   no `g` factor at all), and the observation at `s` is exactly where a
///   spliced interval bin's hybrid accumulation is charged.
/// - **The gamma-multiplier density does not cancel, at any `t ≥ s` including
///   `t = s`.** σ² is state-independent, but the set of multipliers a state
///   consumes is gated on that state, so an offset can add or remove a term;
///   and the proposal weight carries no multiplier density at all, so the
///   substep-`s` term has nothing to cancel against. See
///   [`fold_gamma_multiplier_log_density_substep`].
///
/// # Arguments
///
/// `cum_seed`/`acc_seed` are the candidate's own partial flow accumulation
/// carried into substep `s` — the prefix half of the first observation bin the
/// splice straddles. `Ok(NEG_INFINITY)` means the splice is impossible (a
/// recorded flow cannot be produced at the shifted state, an observation has
/// zero density, or the `balance {}` rewrite does not transport the offset);
/// the walk stops at the first such term.
#[allow(clippy::too_many_arguments)]
pub fn splice_log_ratio(
    model: &CompiledModel,
    reference: &PGASTrajectory,
    params: &[f64],
    obs_model: &super::multi_stream_obs::MultiStreamObsModel,
    obs_at_substep: &ObsAtSubstep,
    per_eval: Option<&[f64]>,
    baseline: &ReferenceBaseline,
    substep: usize,
    offset: &[i64],
    cum_seed: &[u64],
    acc_seed: &[u64],
    carry_seed: &[f64],
) -> Result<f64, SimError> {
    // Keeping the current ancestry is the identity move: every term is its own
    // baseline. Short-circuit it exactly, without arithmetic.
    //
    // A zero compartment offset is not sufficient. Two particles can
    // agree on compartment counts and disagree on the partly-filled interval
    // bin (or deterministic fractional carry) they carry into `substep` —
    // routine immediately after a resample duplicates particles — and the
    // observation closing that bin or a later deterministic step then scores
    // differently. The identity holds only if all accumulator seeds also
    // match the baseline's own state entering `substep`; otherwise fall
    // through and let the walk charge the difference.
    if offset.iter().all(|&d| d == 0)
        && cum_seed == baseline.cum_at[substep].as_slice()
        && acc_seed == baseline.acc_at[substep].as_slice()
        && carry_seed == baseline.carry_at[substep].as_slice()
    {
        return Ok(0.0);
    }

    let n_comp = offset.len();
    let mut cum_flows = cum_seed.to_vec();
    let mut acc = acc_seed.to_vec();
    let mut determ_carry = carry_seed.to_vec();
    let mut shifted_before = vec![0i64; n_comp];
    let mut shifted_after = vec![0i64; n_comp];
    let real_s = RealState::new(model.real_local_to_global.len());
    let mut total = 0.0;

    for t in substep..reference.substeps.len() {
        let rec = &reference.substeps[t];
        for i in 0..n_comp {
            shifted_before[i] = rec.counts_before[i] + offset[i];
            shifted_after[i] = rec.counts_after[i] + offset[i];
        }

        if t > substep {
            let td = log_transition_density_substep(
                model, &shifted_before, &rec.flows, &rec.gammas, &mut determ_carry, params,
                rec.t0, rec.dt_substep, per_eval,
            )?;
            if !td.is_finite() {
                return Ok(f64::NEG_INFINITY);
            }
            total += td - baseline.td[t];
        } else if model.has_deterministic_transitions {
            // Advance deterministic carry across substep `substep` without
            // adding `td - baseline.td[substep]` (that factor is already in the
            // ancestor proposal weight).
            let td = log_transition_density_substep(
                model, &shifted_before, &rec.flows, &rec.gammas, &mut determ_carry, params,
                rec.t0, rec.dt_substep, per_eval,
            )?;
            if !td.is_finite() {
                return Ok(f64::NEG_INFINITY);
            }
        }

        // The gamma multipliers, at every t from `substep` on — including
        // `t == substep`, unlike the transition factor. The proposal weight is
        // `log_weights[j] + log_transition_density_substep(..)`, and that
        // function does not carry the multiplier density, so there is nothing
        // for the substep-`substep` gamma term to cancel against.
        let mut gamma_ll = 0.0;
        let gamma_consumed = fold_gamma_multiplier_log_density_substep(
            model, &shifted_before, &rec.gammas, params,
            rec.t0, rec.dt_substep, per_eval, &mut gamma_ll,
        )?;
        if gamma_consumed != rec.gammas.len() {
            // The shifted state skips a source group or a zero-rate member that
            // the record's positional gamma binding assumed. Unproducible noise.
            return Ok(f64::NEG_INFINITY);
        }
        total += gamma_ll - baseline.gamma[t];

        // A `balance {}` model rewrites one compartment from an expression over
        // the others every substep, so the constant offset only survives if the
        // expression transports it. Verify rather than assume: the recorded
        // (unshifted) state satisfies this fixed point by construction, so a
        // failure here means the shift is not a path this model can produce.
        if let Some(bal) = &model.balance {
            let mut int_s = IntState::new(n_comp);
            int_s.counts.copy_from_slice(&shifted_after);
            let ctx = EvalCtx {
                model, int_s: &int_s, real_s: &real_s, params,
                t: rec.t0 + rec.dt_substep, dt: rec.dt_substep,
                projected: None, aux: None, int_float_override: None, per_eval: None,
            obs_flows: None, in_observation: false };
            if (eval_resolved(&bal.expr, &ctx).round() as i64)
                != shifted_after[bal.local_int_idx]
            {
                return Ok(f64::NEG_INFINITY);
            }
        }

        for (i, &f) in rec.flows.iter().enumerate() {
            cum_flows[i] += f;
        }
        if let Some(&obs_idx) = obs_at_substep.get(&t) {
            obs_model.fold_into_acc(&cum_flows, &mut acc);
            let ll = obs_model.log_likelihood_from_flows_and_counts(
                &acc, &shifted_after, obs_idx, params);
            if !ll.is_finite() {
                return Ok(f64::NEG_INFINITY);
            }
            total += ll - baseline.obs_ll[t];
            cum_flows.fill(0);
            obs_model.reset_due_acc(obs_idx, &mut acc);
        }
    }
    Ok(total)
}

/// Fill `ancestor_log_w` with the reference particle's ancestor-sampling weights.
///
/// Lindsten, Jordan & Schön (2014), "Particle Gibbs with Ancestor Sampling",
/// JMLR 15:2145–2184, Eq. (3) / Eq. (17): the reference's ancestor index `a^N_s`
/// is drawn with `P(a^N_s = j) ∝ w̃_j`, where
///
/// ```text
///   log w̃_j = log w_{s-1}^j  +  log f_θ(x'_s | x_{s-1}^j).
/// ```
///
/// Both factors are required. `log_weights[j] = log w_{s-1}^j` is the prior
/// probability of ancestor path `j` (the previous substep's importance weight);
/// `td = log f_θ(x'_s | x_{s-1}^j)` is the likelihood of the reference's move
/// from that ancestor's state to its substep-`s` state `x'_s`. The common future
/// factor `p_θ(x'_{s+1:T}, y_{s:T} | x'_s)` is independent of `j` and cancels in
/// the softmax, so it is omitted.
///
/// The candidate states are the pre-resample ensemble
/// (`prev_counts_for_ancestor[j]`, captured before the step-1 resample in
/// [`csmc_as`]), so the
/// paired prior weight is `log_weights[j]` — the pre-resample importance weight
/// of the *same* original slot `j` (the resample never reshuffles `log_weights`).
/// Dropping it biases the draw whenever the incoming weights are non-uniform
/// (every substep following an observation) and forfeits the Theorem-1 invariance
/// of the PGAS kernel.
///
/// # Every slot, including the reference's, is scored at its own state
///
/// `prev_counts_for_ancestor[j_ref]` is the reference slot's realized
/// end-of-`s−1` state, which is **not** `reference.substeps[s].counts_before`
/// once an earlier splice this sweep has re-anchored the slot: it is that value
/// plus the accumulated constant offset `Δ`, and `Δ` persists for the rest of
/// the sweep. Scoring the reference slot at the recorded (unshifted) state
/// instead breaks the one cancellation the accept/reject ratio is built on —
/// [`splice_log_ratio`] starts its transition sum at `s+1` *because* the
/// substep-`s` factor `f_θ(u'_s | x^j_{s-1})` is already in this weight for the
/// same `j`. Evaluate the two at different states and `α` acquires a spurious
/// `f_θ(u'_s | x_ref + Δ) / f_θ(u'_s | x_ref)`, which is not π-invariant.
///
/// Extracted from [`csmc_as`] and made `pub` so this weight — the quantity the
/// invariance proof hinges on — is unit-testable in isolation.
#[allow(clippy::too_many_arguments)]
pub fn fill_ancestor_log_weights(
    ancestor_log_w: &mut [f64],
    model: &CompiledModel,
    prev_counts_for_ancestor: &[Vec<i64>],
    prev_carry_for_ancestor: &[Vec<f64>],
    ref_flows: &[u64],
    ref_gammas: &[f64],
    log_weights: &[f64],
    params: &[f64],
    t: f64,
    step_dt: f64,
    per_eval: Option<&[f64]>,
) -> Result<(), SimError> {
    // Parallel: each slot is an independent transition-density eval over
    // a read-only state; the categorical draw in `csmc_as` reads the buffer only
    // after this barrier, so concurrency is byte-identical to a serial loop.
    let results: Vec<Result<(), SimError>> = ancestor_log_w
        .par_iter_mut()
        .enumerate()
        .map(|(j, slot)| {
            // Ancestor states are the pre-resample ensemble.
            let mut carry = prev_carry_for_ancestor
                .get(j)
                .cloned()
                .unwrap_or_default();
            let td = log_transition_density_substep(
                model, &prev_counts_for_ancestor[j], ref_flows, ref_gammas, &mut carry,
                params, t, step_dt, per_eval,
            )?;
            // Eq (17): log w̃_j = log w_{s-1}^j + log f_θ(x'_s | x_{s-1}^j).
            *slot = log_weights[j] + td;
            Ok(())
        })
        .collect();
    for r in results {
        r?;
    }
    Ok(())
}

/// One free particle's initial state `x₀`: a draw from the model's declared
/// `init {}` law, with the declared `balance {}` constraint re-applied.
///
/// The CSMC sweep's free particles and the unconditional initialization pass
/// ([`super::pgas_init`]) both call it, so the two cannot drift on what a free
/// draw is. For a deterministic `init {}` the seam consumes nothing from `rng`
/// and every particle gets the same state.
///
/// The balance constraint is the declared expression, evaluated as
/// `lifecycle.rs` evaluates it every substep, whatever its form (not only
/// `total_pop − Σothers`).
pub(crate) fn draw_free_particle_initial_state(
    model: &CompiledModel,
    params: &[f64],
    rng: &mut StatefulRng,
    per_eval: Option<&[f64]>,
) -> Result<Vec<i64>, SimError> {
    let (int_s, real_s) = model.initial_state_draw(params, rng)?;
    let mut c = int_s.counts;
    if let Some(ref bal) = model.balance {
        let int_view = crate::state::IntState::from_vec(c.clone());
        let ctx = crate::propensity::EvalCtx {
            model, int_s: &int_view, real_s: &real_s, params,
            t: model.model.simulation.t_start, dt: 0.0, projected: None, aux: None,
            int_float_override: None, per_eval,
        obs_flows: None, in_observation: false };
        c[bal.local_int_idx] =
            crate::resolved_expr::eval_resolved(&bal.expr, &ctx).round() as i64;
    }
    Ok(c)
}

/// Run one CSMC-AS sweep: draw X' ~ p(X | θ, y) conditioned on
/// the reference trajectory.
///
/// Returns a new trajectory + diagnostics.
pub fn csmc_as(
    model: &CompiledModel,
    params: &[f64],
    // Read only for its length, which sizes the per-observation ESS profile;
    // the values are scored through `obs_model`.
    observations: &[Observation],
    reference: &PGASTrajectory,
    n_particles: usize,
    dt: f64,
    obs_model: &super::multi_stream_obs::MultiStreamObsModel,
    seed: u64,
    obs_at_substep: &ObsAtSubstep,
    // The run's effect plan ([`pgas_effect_plan`]), the same one the reference
    // producer fired by.
    plan: &crate::effect_plan::EffectPlan,
    // Stamped onto every particle RNG below, so the choice rides on the
    // particle rather than on whichever rayon worker happens to steal it.
    binomial: crate::rng::BinomialAlgorithm,
    // Run the ancestor-sampling move at all (`ancestor_sampling = false` on
    // the method disables it). `false` is plain particle Gibbs — Andrieu,
    // Doucet & Holenstein (2010, JRSS-B 72:269-342) — which is a valid kernel
    // on its own: ancestor sampling is Lindsten-Jordan-Schön's mixing
    // addition, and removing it leaves the invariant distribution intact. The
    // reference then keeps its own ancestry at every substep, and the
    // Eq.-(17) density pass, the SpliceGuard, and the suffix-ratio Metropolis
    // step are all skipped. A diagnostic control, not a recommendation: it is
    // what separates "AS is contributing to renewal" from "renewal comes from
    // the filter alone" on a real fit.
    ancestor_sampling: bool,
) -> Result<(PGASTrajectory, CSMCDiagnostics), SimError> {
    refuse_joint_gamma_in_pgas(model)?;
    let t_start = model.model.simulation.t_start;
    let n_substeps = reference.substeps.len();
    // Stage the per-eval prologue once for this sweep (θ = `params` fixed
    // across the conditional filter; NUTS perturbs θ only between sweeps)
    // and thread it into every producer/density eval below. `None` ⇒ on-demand.
    let staged_eval =
        crate::resolved_expr::stage_eval(model, params, t_start, dt)?;
    let staged = staged_eval.as_ref();
    let per_eval = staged.and_then(|s| s.bindings());
    let n_tr = model.model.transitions.len();
    let j_ref = n_particles - 1; // reference particle is the last slot

    // One backward pass over the reference, so each ancestor-sampling
    // draw below can refuse — in O(n_compartments) — a splice whose constant
    // state offset would make one of the reference's own recorded flows
    // impossible further down the trajectory.
    let splice_guard = SpliceGuard::from_reference(model, reference, plan);

    // The reference's own per-substep densities, so the ancestor
    // accept/reject ratio below is accumulated as a difference against a common
    // baseline rather than as two large cancelling sums.
    let baseline =
        reference_baseline(model, reference, params, obs_model, obs_at_substep, per_eval)?;

    // Per-particle RNGs via ChaCha8 stream counter.
    let mut rngs = init_particle_rngs(seed, n_particles, 0, binomial);

    // Each free particle draws its own initial state, through the same seam
    // every forward path uses. For a model whose `init {}` declares a law that
    // is a genuine per-particle draw — the spread CSMC selects among, and what
    // makes an initial-state parameter estimable at all. For a deterministic
    // `init {}` the seam consumes nothing from the RNG and every free particle
    // gets the same state.
    let mut counts: Vec<Vec<i64>> = (0..n_particles)
        .map(|j| -> Result<Vec<i64>, SimError> {
            if j == j_ref {
                return Ok(reference.initial_counts.clone());
            }
            draw_free_particle_initial_state(model, params, &mut rngs[j], per_eval)
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Per-particle per-substep flows (reset each substep)
    let mut substep_flows: Vec<Vec<u64>> = (0..n_particles)
        .map(|_| vec![0u64; n_tr])
        .collect();
    let mut substep_gammas: Vec<Vec<f64>> = (0..n_particles)
        .map(|_| Vec::new())
        .collect();

    // Known limitation (docs/dev/incidents/2026-06-07-chain-binomial-stale-
    // real-state.md, §inference scope): CSMC free particles track integer
    // counts only — no real reservoir is advanced (no RK4 step in the loop
    // below). Per-particle zeroed RealStates make rates coupling to a real
    // compartment read 0. For real-free models (n_real == 0) these are empty.
    let n_real = model.real_local_to_global.len();
    let mut particle_reals: Vec<crate::state::RealState> = (0..n_particles)
        .map(|_| crate::state::RealState::new(n_real))
        .collect();

    // Cumulative flows since last observation (per-transition tally), and the
    // per-particle per-Interval-stream persistent `acc` bin, folded once per
    // observation interval and reset per-stream. It travels with the particle
    // at resampling exactly like `cum_flows`.
    let mut cum_flows: Vec<Vec<u64>> = (0..n_particles)
        .map(|_| vec![0u64; n_tr])
        .collect();
    let n_acc = obs_model.n_interval_streams();
    let mut acc: Vec<Vec<u64>> = (0..n_particles)
        .map(|_| vec![0u64; n_acc])
        .collect();
    // Per-particle deterministic fractional carries (empty inner vecs when the
    // model has no `@ deterministic(...)` transitions). Travels with the
    // particle at resampling and ancestor re-anchoring just like `acc`.
    let mut determ_carry: Vec<Vec<f64>> = (0..n_particles)
        .map(|_| model.initial_determ_carry())
        .collect();

    // Store initial counts per particle before propagation (for traceback).
    // Needed because under a random `init {}` law each free particle draws its
    // own initial state. These are x₀ — the state the `init {}` law scores —
    // so they are taken before the origin batch below.
    let initial_counts_per_particle: Vec<Vec<i64>> = counts.to_vec();

    // The effects at t_start map each x₀ to its substep-0 pre-state. Free
    // particles apply the origin batch to their own draw. The reference slot's
    // pre-state is read from the record it is conditioned on, not recomputed:
    // the reference walk applied the same map to the same x₀, and reading it
    // keeps the `prev_counts` bookkeeping below on the post-origin state the
    // reference had. Both are no-ops when the batch is empty.
    for (j, c) in counts.iter_mut().enumerate() {
        if j != j_ref {
            apply_origin_to_counts(model, plan, c, params, dt)?;
        }
    }
    counts[j_ref] = post_origin_counts(model, reference, params, dt)?;

    // History for traceback
    let mut history_counts_before: Vec<Vec<Vec<i64>>> = Vec::with_capacity(n_substeps);
    let mut history_counts_after: Vec<Vec<Vec<i64>>> = Vec::with_capacity(n_substeps);
    let mut history_flows: Vec<Vec<Vec<u64>>> = Vec::with_capacity(n_substeps);
    let mut history_gammas: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_substeps);
    let mut ancestors: Vec<Vec<usize>> = Vec::with_capacity(n_substeps);

    // Weights (log-space)
    let mut log_weights = vec![0.0f64; n_particles];

    // Resampling RNG — uses a reserved high stream index so it never
    // collides with per-particle streams (which use [0, n_particles)).
    let mut resample_rng = StatefulRng::new_stream(seed, RESAMPLE_RNG_STREAM);

    // Per-particle scratch buffers
    let mut scratches: Vec<StepScratch> = (0..n_particles)
        .map(|_| StepScratch::new(model))
        .collect();

    // Previous states (for ancestor sampling: need state before propagation)
    let mut prev_counts: Vec<Vec<i64>> = counts.clone();
    let mut prev_carry: Vec<Vec<f64>> = determ_carry.clone();

    // Diagnostic: count substeps where ancestor sampling is degenerate
    // (no particle can reach the reference state → reference stays self-connected)
    let mut n_degenerate: usize = 0;
    // How often an ancestry was actually drawn, and how often ancestor
    // sampling was consequently skipped. Counters only — no RNG.
    let mut n_resampled: usize = 0;
    let mut n_as_skipped_no_resample: usize = 0;
    // Ancestor-sampling acceptance accounting. Counters only — they consume
    // no RNG, so trajectories stay bit-identical.
    let mut n_as_proposed: usize = 0;
    let mut n_as_accepted: usize = 0;
    let mut n_as_refused_inadmissible: usize = 0;
    // The same acceptance, kept resolved by position in the series. The
    // sweep-level rate averages over the gradient the ancestor move is expected
    // to have — grafting is harder the further back it happens — so the scalar
    // cannot test the claim it is quoted for. Same bins as `renewal_bins`
    // below, through the same type, so the two profiles line up substep for
    // substep. Counters only, no RNG.
    let mut as_accept_bins = PositionBins::new(n_substeps);
    // And the ratio behind each of those decisions, which the accept
    // test computes and discards. The outcome counters say how often the move
    // landed; this says how far from landing the ones that did not were.
    // Counters only, no RNG.
    let mut as_logalpha = AcceptRatioTally::new();

    // The filter weights' own degeneracy — a different vector from
    // `ancestor_log_w` below, and a different failure. `n_degenerate` counts
    // substeps where no ancestor could reach the reference; this counts
    // observation substeps where no particle could explain the data. Counters
    // only, consuming no RNG, so trajectories stay bit-identical.
    let mut weight_collapse = WeightCollapseTally::new(n_particles, observations.len());

    // Ancestor-move starvation instrument (see the field docs on
    // [`CSMCDiagnostics`]): how much of the ensemble each AS step could choose
    // among, before and after the SpliceGuard mask. Counters only — no RNG.
    let mut as_finite_frac_sum: f64 = 0.0;
    let mut as_admissible_frac_sum: f64 = 0.0;
    let mut n_as_starved: usize = 0;
    // How far the categorical's mass spreads over those candidates,
    // on the same two sides of the mask. The fractions count candidates; these
    // count the choices the draw actually has among them. Counters only — no
    // RNG. Their own denominator (steps with something to measure) lives in
    // `AncestorEssMean`, which is why they are types and not two more sums.
    let mut as_ess_pre = AncestorEssMean::new();
    let mut as_ess_post = AncestorEssMean::new();
    // Denominator for the two means above: substeps where the AS density pass
    // actually ran. Distinct from `n_resampled` because `ancestor_sampling =
    // false` resamples without ever evaluating ancestor weights — the means
    // must then read `NaN` ("no data"), not `0.0` ("measured empty").
    let mut n_as_eval_steps: usize = 0;

    // Pre-allocated buffer for ancestor sampling weights (reused each substep)
    let mut ancestor_log_w = vec![f64::NEG_INFINITY; n_particles];

    // An observation at t_start weights every particle on its post-origin
    // state, over an empty interval, before substep 0 — as the bootstrap filter
    // and the complete-data density score it. The first substep's resample then
    // draws from those weights (and ancestor sampling there is legal).
    if let Some(obs_idx) = obs_at_substep.at_origin() {
        for ((lw, a), (cflows, cnt)) in log_weights
            .iter_mut()
            .zip(acc.iter_mut())
            .zip(cum_flows.iter().zip(counts.iter()))
        {
            obs_model.fold_into_acc(cflows, a);
            *lw = obs_model.log_likelihood_from_flows_and_counts(a, cnt, obs_idx, params);
            obs_model.reset_due_acc(obs_idx, a);
        }
        if n_substeps > 0 {
            weight_collapse.record(0, obs_idx, &log_weights);
        }
    }

    for s in 0..n_substeps {
        // Tile against the grid carried by the reference trajectory (built once
        // in run_pgas); every particle shares it, so free particles and the
        // reference advance over identical (t0, dt_substep). Under snap these are
        // (t_start + s·dt, dt).
        let t = reference.substeps[s].t0;
        let step_dt = reference.substeps[s].dt_substep;

        // Cache the pre-resample particle state for ancestor sampling. The
        // ancestor weight pairs candidate state `j` with `log_weights[j]`, the
        // pre-resample weight of slot `j`, so the states must be the
        // pre-resample ensemble too. States saved after the resample are
        // relabelled by it, and on observation-tight steps with heterogeneous
        // pre-step states (spatial models with very different patch
        // prevalences) the draw would then select the wrong ancestor index.
        // With ancestor sampling disabled these snapshots have no consumer, so
        // they are skipped along with the density pass; empty vectors are never
        // read (the AS branch below is unreachable).
        let (
            prev_counts_for_ancestor,
            prev_cum_flows_for_ancestor,
            prev_acc_for_ancestor,
            prev_carry_for_ancestor,
        ): (Vec<Vec<i64>>, Vec<Vec<u64>>, Vec<Vec<u64>>, Vec<Vec<f64>>) = if ancestor_sampling {
            // The interval accumulators and deterministic carries must be
            // snapshotted here, in the same index space as
            // `prev_counts_for_ancestor`. `ref_ancestor` indexes the
            // pre-resample ensemble, while `cum_flows`/`acc`/`determ_carry` are
            // permuted by the resample below — reading `[ref_ancestor]` after
            // it would silently pair one particle's state with another's
            // accumulators.
            (counts.clone(), cum_flows.clone(), acc.clone(), determ_carry.clone())
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        // ── 1. Resample free particles (ancestor selection from prev weights) ──
        // Between observations there is no new information, so every weight is
        // equal and resampling would only duplicate particles for nothing. Skip
        // it — and record that we skipped, because ancestor sampling below is
        // only a legal move where an ancestry was actually drawn. The test is
        // the one the unconditional filters use: normalised log weights exactly
        // equal, so weights that differ at all are resampled and the weight
        // they carry is never dropped.
        let did_resample = !log_weights_all_equal(&log_weights);

        let substep_ancestors: Vec<usize> = if !did_resample {
            // Identity: each particle is its own ancestor.
            (0..n_particles).collect()
        } else {
            // The conditional resample. The reference keeps itself and
            // the other `n-1` slots draw independently from `categorical(W)`
            // over the whole ensemble — including the reference, so its history
            // is inherited as often as its weight warrants. See
            // `conditional_multinomial_resample` for why this is not the
            // systematic scheme the unconditional filters use.
            let indices =
                conditional_multinomial_resample(&log_weights, j_ref, &mut resample_rng);
            let mut new_counts = Vec::with_capacity(n_particles);
            let mut new_cum_flows = Vec::with_capacity(n_particles);
            // The per-stream `acc` bins travel with the particle, following
            // exactly the `cum_flows` resampling (reference kept, free particles
            // take their ancestor's bins).
            let mut new_acc = Vec::with_capacity(n_particles);
            let mut new_carry = Vec::with_capacity(n_particles);
            // No `j == j_ref` arm: `indices[j_ref] == j_ref` by construction, so
            // the reference keeps itself through the ordinary path.
            for j in 0..n_particles {
                new_counts.push(counts[indices[j]].clone());
                new_cum_flows.push(cum_flows[indices[j]].clone());
                new_acc.push(acc[indices[j]].clone());
                new_carry.push(determ_carry[indices[j]].clone());
            }
            counts = new_counts;
            cum_flows = new_cum_flows;
            acc = new_acc;
            determ_carry = new_carry;
            n_resampled += 1;
            indices
        };

        // Save pre-propagation states for ancestor sampling
        for j in 0..n_particles {
            prev_counts[j].copy_from_slice(&counts[j]);
            prev_carry[j].copy_from_slice(&determ_carry[j]);
        }

        // ── 2. Propagate free particles (parallel) ──
        // Each particle writes only its own slot and draws from its own RNG
        // stream (`rngs[j]`), so concurrent execution is byte-identical to the
        // serial loop — the same Common-Random-Numbers property PF/IF2/PMMH
        // already rely on. The reference particle (`j_ref`) is clamped below,
        // not propagated. Pinned by the `RAYON_NUM_THREADS` 1-vs-N invariance
        // gate (`tests/gate_pgas_thread_invariance.rs`).
        let prop_results: Vec<Result<(), SimError>> = counts.par_iter_mut()
            .zip(substep_flows.par_iter_mut())
            .zip(determ_carry.par_iter_mut())
            .zip(particle_reals.par_iter_mut())
            .zip(rngs.par_iter_mut())
            .zip(scratches.par_iter_mut())
            .zip(substep_gammas.par_iter_mut())
            .enumerate()
            .map(|(j, ((((((cnt, flows), carry), real), rng), scratch), gammas))| {
                if j == j_ref { return Ok(()); }
                // Reset substep flows
                for f in flows.iter_mut() { *f = 0; }
                scratch.gamma_used.clear();

                // Populate the due batch step_one applies: the same plan the
                // reference producer fired by at substep `s`, so free particles and
                // the (clamped) reference fire identically.
                fill_producer_batch(model, plan, s, &mut scratch.effect_batch);
                step_one(
                    model, cnt, flows, carry, real,
                    // `step_dt` is the realized substep (clipped under Exact).
                    // `staged`: staged once for this sweep, threaded in.
                    params, t, step_dt, staged, rng, scratch,
                )?;

                std::mem::swap(gammas, &mut scratch.gamma_used);
                Ok(())
            })
            .collect();
        for r in prop_results { r?; }

        // ── 3. Clamp the reference particle's noise ──
        // The reference contributes its recorded flows and gamma multipliers;
        // the state they act on is settled in step 4, because ancestor sampling
        // may re-anchor this slot on a different prefix. `prev_counts[j_ref]`
        // currently holds the reference slot's own realized end-of-(s−1) state
        // (saved before step 2 — the resample never reshuffles the reference
        // slot).
        let ref_rec = &reference.substeps[s];
        substep_flows[j_ref].copy_from_slice(&ref_rec.flows);
        substep_gammas[j_ref].clear();
        substep_gammas[j_ref].extend_from_slice(&ref_rec.gammas);

        // ── 4. Ancestor sampling for reference particle ──
        // Draw the reference's ancestor a^N_s ∝ w̃_j = w_{s-1}^j · f_θ(x'_s |
        // x_{s-1}^j) (Lindsten, Jordan & Schön 2014, Eq. 3/17). The reference's
        // own gamma noise enters the density (given this noise, how likely is
        // reaching x'_s from ancestor j?). `fill_ancestor_log_weights` owns the
        // weight formula; the categorical draw + lineage bookkeeping stay here.
        //
        // This move is legal only where step 1 actually drew an
        // ancestry. Where it did not, every particle kept its own history, so
        // the ancestry is the identity and moving the reference onto another
        // particle's prefix produces a configuration the resampling step gave
        // probability zero — outside the support of the distribution this kernel
        // is supposed to leave invariant. The gate is `did_resample`, a fact
        // about what step 1 did, deliberately not "does this substep carry an
        // observation": weights can come out equal even at an observation (every
        // particle scoring it identically), and then the resample is skipped and
        // an ancestor move here would be exactly the invalid one. LJS §6 permit
        // performing ancestor sampling only on some substeps; the cost is mixing.
        // With `ancestor_sampling = false` the reference keeps its own
        // ancestry unconditionally — the same bookkeeping as the
        // no-resample case, minus its counter. Note the AS-off kernel
        // consumes no `resample_rng` draws here, so AS-off runs are not
        // draw-couplable to AS-on runs; comparisons are distributional.
        if !did_resample || !ancestor_sampling {
            if !did_resample {
                n_as_skipped_no_resample += 1;
            }
            let mut step_ancestors = substep_ancestors;
            step_ancestors[j_ref] = j_ref;
            ancestors.push(step_ancestors);
            for i in 0..counts[j_ref].len() {
                counts[j_ref][i] =
                    prev_counts[j_ref][i] + (ref_rec.counts_after[i] - ref_rec.counts_before[i]);
            }
        } else {
            fill_ancestor_log_weights(
                &mut ancestor_log_w,
                model,
                &prev_counts_for_ancestor,
                &prev_carry_for_ancestor,
                &ref_rec.flows,
                &ref_rec.gammas,
                &log_weights,
                params,
                t,
                step_dt,
                per_eval,
            )?;

            // Starvation instrument, half 1: how many particles are alive and
            // can host the reference's recorded step (finite Eq.-17 weight).
            let n_finite = ancestor_log_w.iter().filter(|w| w.is_finite()).count();
            // And how much of the categorical those finite weights
            // spread over. Taken here, on the unmasked vector, because the mask
            // overwrites it in place and leaves no way to recover what the
            // density alone had concentrated.
            as_ess_pre.record(&ancestor_log_w);

            // Refuse a candidate whose splice would shift the reference's
            // remaining recorded flows onto states that cannot produce them.
            splice_guard.mask_inadmissible(
                &mut ancestor_log_w,
                s,
                &prev_counts_for_ancestor,
                &ref_rec.counts_before,
                j_ref,
            );

            // Half 2: what actually remains selectable after the guard. At most
            // one survivor (the reference, or nothing) means no alternative
            // ancestor existed — the move was starved before any ratio ran.
            let n_admissible = ancestor_log_w.iter().filter(|w| w.is_finite()).count();
            // The vector the categorical below actually draws from.
            as_ess_post.record(&ancestor_log_w);
            n_as_eval_steps += 1;
            as_finite_frac_sum += n_finite as f64 / n_particles as f64;
            as_admissible_frac_sum += n_admissible as f64 / n_particles as f64;
            if n_admissible <= 1 {
                n_as_starved += 1;
            }

            // Propose from categorical(softmax(ancestor_log_w)) — the screened
            // Eq.-(17) weights, used as LJS §6.1's independence proposal `ρ̂`.
            // Degenerate case (all -inf): keep the reference's own history to
            // maintain internal consistency — the reference's flows at
            // substep s were produced from the reference's state at s-1.
            let proposed = match sample_categorical_log(&ancestor_log_w, &mut resample_rng) {
                Some(j) => j,
                None => { n_degenerate += 1; j_ref }
            };

            // Accept/reject (LJS Eq. 21). Eq. (17) omits the spliced suffix's
            // dependence on the ancestor, which for camdl's state-dependent flow
            // densities does not cancel; the MH step compensates. Everything but
            // the suffix ratio cancels — see `splice_log_ratio`.
            let ref_ancestor = if proposed == j_ref {
                j_ref
            } else {
                n_as_proposed += 1;
                let offset_of = |state: &[i64]| -> Vec<i64> {
                    state.iter().zip(&ref_rec.counts_before).map(|(a, b)| a - b).collect()
                };
                let log_s_prop = splice_log_ratio(
                    model, reference, params, obs_model, obs_at_substep, per_eval,
                    &baseline, s,
                    &offset_of(&prev_counts_for_ancestor[proposed]),
                    &prev_cum_flows_for_ancestor[proposed],
                    &prev_acc_for_ancestor[proposed],
                    &prev_carry_for_ancestor[proposed],
                )?;
                // The current ancestry's own suffix ratio. Exactly zero — and
                // free — until some earlier splice this sweep has already
                // offset the reference slot.
                let log_s_ref = splice_log_ratio(
                    model, reference, params, obs_model, obs_at_substep, per_eval,
                    &baseline, s,
                    &offset_of(&prev_counts[j_ref]),
                    &cum_flows[j_ref],
                    &acc[j_ref],
                    &prev_carry[j_ref],
                )?;
                let accept = if log_s_prop == f64::NEG_INFINITY {
                    n_as_refused_inadmissible += 1;
                    false
                } else if log_s_ref == f64::NEG_INFINITY {
                    // The chain cannot be sitting on a zero-density suffix, but
                    // if it somehow is, any finite proposal is an improvement.
                    true
                } else {
                    let log_alpha = log_s_prop - log_s_ref;
                    // The ratio itself, before the coin consumes it.
                    // Only this branch: the two above have no ratio — one
                    // refuses a zero-density proposal (counted by
                    // `n_as_refused_inadmissible`), the other escapes a
                    // zero-density reference — and entering them as ∓∞ would
                    // put an infinity in a published median, which serializes
                    // to `null` and reads as "no data".
                    as_logalpha.record(log_alpha);
                    log_alpha >= 0.0 || resample_rng.uniform().ln() < log_alpha
                };
                // Which tenth of the series this decision fell in.
                // Recorded for every proposal, including the ones the exact
                // suffix ratio refused outright — those are rejections of the
                // move, and dropping them would report an acceptance rate over
                // a denominator the sweep never had.
                as_accept_bins.record(s, accept);
                if accept {
                    n_as_accepted += 1;
                    proposed
                } else {
                    j_ref
                }
            };

            // Re-anchor. The reference slot descends from `ref_ancestor`, so its
            // pre-state is that ancestor's end-state — otherwise the traceback
            // stitches a record whose `counts_before` is the reference's own and
            // the returned trajectory jumps in state at the splice, a jump
            // `complete_data_loglik` never charges. Applying the
            // reference's recorded net delta to the new pre-state carries the
            // substep's realized change (transitions, and — where
            // `SpliceGuard` admitted the splice — nothing else) onto the new
            // lineage, which is exactly the constant-offset shift.
            if ref_ancestor != j_ref {
                prev_counts[j_ref].copy_from_slice(&prev_counts_for_ancestor[ref_ancestor]);
                prev_carry[j_ref].copy_from_slice(&prev_carry_for_ancestor[ref_ancestor]);
                // The flow accumulators are part of the extended state
                // for an Interval (incidence) stream — the observation closing a
                // bin scores flows summed since the bin opened. The reference
                // slot descends from `ref_ancestor`, so the bin it is
                // halfway through is that ancestor's, not its own. Without this
                // re-sync the filter weight the slot receives at the next
                // observation scores a bin no trajectory in the ensemble ever
                // walked, and the traceback returns a hybrid interval no weight
                // ever saw. Both snapshots are in the pre-resample index space
                // `ref_ancestor` lives in.
                cum_flows[j_ref].copy_from_slice(&prev_cum_flows_for_ancestor[ref_ancestor]);
                acc[j_ref].copy_from_slice(&prev_acc_for_ancestor[ref_ancestor]);
            }
            for i in 0..counts[j_ref].len() {
                counts[j_ref][i] =
                    prev_counts[j_ref][i] + (ref_rec.counts_after[i] - ref_rec.counts_before[i]);
            }

            // Record ancestor for reference particle
            let mut step_ancestors = substep_ancestors;
            step_ancestors[j_ref] = ref_ancestor;
            ancestors.push(step_ancestors);
        }

        // Advance the reference slot's deterministic fractional carry across
        // substep `s` from its (possibly re-anchored) pre-step state so the
        // next substep sees the exact post-step carry.
        if model.has_deterministic_transitions {
            determ_carry[j_ref].copy_from_slice(&prev_carry[j_ref]);
            let _ = log_transition_density_substep(
                model,
                &prev_counts[j_ref],
                &ref_rec.flows,
                &ref_rec.gammas,
                &mut determ_carry[j_ref],
                params,
                t,
                step_dt,
                per_eval,
            )?;
        }

        // Accumulate cumulative flows
        for j in 0..n_particles {
            for (i, &f) in substep_flows[j].iter().enumerate() {
                cum_flows[j][i] += f;
            }
        }

        // ── 5. Compute weights — joint across all streams (parallel) ──
        // Each particle's obs-likelihood is independent; we fold the per-particle
        // cum_flows reset into the same pass. `counts` is read-only here.
        if let Some(&obs_idx) = obs_at_substep.get(&s) {
            log_weights.par_iter_mut()
                .zip(cum_flows.par_iter_mut())
                .zip(acc.par_iter_mut())
                .zip(counts.par_iter())
                .for_each(|(((lw, cflows), a), cnt)| {
                    // Fold: close this interval's per-transition `cum_flows`
                    // into the per-stream `acc` before scoring; each slot is
                    // particle-local, so the parallel fold/score/reset is
                    // byte-identical to the serial loop.
                    obs_model.fold_into_acc(cflows, a);
                    *lw = obs_model.log_likelihood_from_flows_and_counts(
                        a, cnt, obs_idx, params);
                    // `cum_flows` blanket-zeroed; the `acc` bins zeroed per
                    // stream, only for the Interval streams scheduled at this
                    // union index.
                    for f in cflows.iter_mut() { *f = 0; }
                    obs_model.reset_due_acc(obs_idx, a);
                });
            // How many particles this observation left able to be
            // drawn. Recorded here, where the weight vector is produced, and
            // not at the final draw: a vector that collapses anywhere but the
            // last weight-setting substep is consumed by the next resample,
            // which replaces it with a uniform distribution and leaves no
            // trace of the collapse by the end of the sweep. Keyed by the
            // observation's index, so the diagnostic names a row of the data.
            weight_collapse.record(s, obs_idx, &log_weights);
        } else {
            // Non-observation substep: uniform weights
            log_weights.fill(0.0);
        }

        // ── 6. Store history ──
        history_counts_before.push(prev_counts.to_vec());
        history_counts_after.push(counts.to_vec());
        history_flows.push(substep_flows.to_vec());
        history_gammas.push(substep_gammas.to_vec());
    }

    // ── Select final trajectory ──
    // This draw fails when the last weight-setting substep left every
    // particle at zero density, and its fallback is the reference slot's index
    // — which is also what a successful draw returns whenever the reference
    // wins. Written as `unwrap_or(j_ref)`, those would be the same event to
    // every caller, so the branch is taken explicitly and records which one
    // ran; the argument for reporting rather than refusing is at
    // [`WeightCollapse`].
    let (k, final_draw_fell_back) =
        match sample_categorical_log(&log_weights, &mut resample_rng) {
            Some(j) => (j, false),
            None => (j_ref, true),
        };
    let weight_collapse = weight_collapse.finish(final_draw_fell_back);

    // The sweep is not refused; `run_pgas` says what happened
    // (`PgasEvent::WeightCollapse`, from the diagnostics this sweep returns).
    // Trace back through ancestry and compute trajectory renewal
    let mut trajectory_substeps = Vec::with_capacity(n_substeps);
    let mut particle = k;
    let mut n_from_ref = 0usize;
    // The same decision, kept resolved in time. Counters only — no RNG,
    // no effect on the path — and the arrays are stack-allocated, so the loop
    // gains one integer divide and one increment per substep.
    let mut renewal_bins = PositionBins::new(n_substeps);
    for s in (0..n_substeps).rev() {
        let renewed = particle != j_ref;
        if !renewed { n_from_ref += 1; }
        renewal_bins.record(s, renewed);
        trajectory_substeps.push(SubstepRecord {
            counts_before: history_counts_before[s][particle].clone(),
            counts_after: history_counts_after[s][particle].clone(),
            flows: history_flows[s][particle].clone(),
            gammas: history_gammas[s][particle].clone(),
            // The realized (t0, dt_substep) are grid properties shared by every
            // particle at substep s — read them from the reference, which carries
            // the grid the swarm tiled against. Under snap == (t_start+s·dt, dt).
            t0: reference.substeps[s].t0,
            dt_substep: reference.substeps[s].dt_substep,
        });
        particle = ancestors[s][particle];
    }
    trajectory_substeps.reverse();

    // Verify: each traceback record tiles contiguously (durations in (0, dt])
    // and its density is finite. A range rather than `rec.t0 == t_start+s·dt`,
    // which a shortened exact substep would violate.
    if cfg!(debug_assertions) {
        let mut prev_end = t_start;
        let mut verify_carry = model.initial_determ_carry();
        for (s, rec) in trajectory_substeps.iter().enumerate() {
            debug_assert!(rec.dt_substep > 0.0 && rec.dt_substep <= dt + 1e-9,
                "traceback substep {s}: dt_substep {} not in (0, dt={dt}]", rec.dt_substep);
            debug_assert!((rec.t0 - prev_end).abs() < 1e-9,
                "traceback substep {s}: t0 {} not contiguous with previous end {prev_end}", rec.t0);
            prev_end = rec.t0 + rec.dt_substep;
            let t = rec.t0;
            let verify_td = log_transition_density_substep(
                model, &rec.counts_before, &rec.flows, &rec.gammas, &mut verify_carry,
                params, t, rec.dt_substep, per_eval,
            );
            if let Ok(td) = verify_td {
                debug_assert!(td.is_finite(),
                    "csmc_as traceback: density is -inf at substep {} (t={:.1}) \
                     counts_before={:?}, flows={:?}",
                    s, t, &rec.counts_before, &rec.flows);
            }
        }
    }

    let trajectory_renewal = 1.0 - n_from_ref as f64 / n_substeps as f64;

    // Initial counts: use the stored per-particle initial state (which
    // includes each free particle's own draw from a random `init {}` law).
    let initial_counts = initial_counts_per_particle[particle].clone();

    let diag = CSMCDiagnostics {
        trajectory_renewal,
        renewal_by_bin: renewal_bins.finish(),
        n_degenerate,
        n_resampled,
        n_as_skipped_no_resample,
        n_substeps,
        n_as_proposed,
        n_as_accepted,
        // `NaN` in every bin the Metropolis step never ran in, by the
        // same rule the renewal profile uses for a bin holding no substep.
        as_accept_by_bin: as_accept_bins.finish(),
        // Both `NaN` when the sweep made no proposal with a finite
        // ratio — including a sweep whose every proposal was refused as
        // zero-density, which measured no ratio even though it proposed. The
        // count says which of those happened.
        as_logalpha_median: as_logalpha.median(),
        as_logalpha_near: as_logalpha.near_frac(),
        n_as_logalpha: as_logalpha.n(),
        n_as_refused_inadmissible,
        weight_collapse,
        // Means over the AS steps that actually evaluated weights; NaN when
        // none did (no resample, or `ancestor_sampling = false`), matching the
        // `as_accept_rate` "no data is not zero" convention.
        as_finite_frac: if n_as_eval_steps > 0 {
            as_finite_frac_sum / n_as_eval_steps as f64
        } else {
            f64::NAN
        },
        as_admissible_frac: if n_as_eval_steps > 0 {
            as_admissible_frac_sum / n_as_eval_steps as f64
        } else {
            f64::NAN
        },
        // Same "no data is not zero" convention, one step finer: these
        // average over the steps that had a selectable weight, so a step the
        // mask emptied is absent from the mean rather than entered as an ESS of
        // zero. `n_as_starved` is where those steps are counted.
        as_ess_pre: as_ess_pre.mean(),
        as_ess_post: as_ess_post.mean(),
        n_as_starved,
    };

    Ok((PGASTrajectory {
        initial_counts,
        substeps: trajectory_substeps,
    }, diag))
}

/// Sample from a categorical distribution parameterized by unnormalized log-weights.
///
/// Applies the log-sum-exp trick for numerical stability: subtracts the max
/// log-weight before exponentiating, then draws from the resulting categorical.
/// Returns `None` if all weights are -inf (degenerate case).
pub(crate) fn sample_categorical_log(log_weights: &[f64], rng: &mut StatefulRng) -> Option<usize> {
    let max_w = log_weights.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !max_w.is_finite() {
        return None;
    }
    let weights: Vec<f64> = log_weights.iter().map(|&w| (w - max_w).exp()).collect();
    let sum: f64 = weights.iter().sum();
    if sum <= 0.0 {
        return None;
    }
    let u = rng.uniform() * sum;
    let mut cum = 0.0;
    for (j, &w) in weights.iter().enumerate() {
        cum += w;
        if cum >= u { return Some(j); }
    }
    Some(weights.len() - 1)
}

// ═══════════════════════════════════════════════════════════════════
// Chain state
// ═══════════════════════════════════════════════════════════════════

/// The chain's whole state: θ (natural and transformed scale), the latent
/// path, the NUTS mass matrix and step size with their adaptation state, and
/// the MH proposal scales and acceptance counts.
struct ChainState {
    params: Vec<f64>,
    transformed: Vec<f64>,
    /// `log p(y, x | θ)` at the chain's current (θ, X).
    log_lik: f64,
    trajectory: PGASTrajectory,
    nuts_mass: super::nuts::MassMatrix,
    nuts_step_size: f64,
    nuts_dual_avg: super::nuts::DualAveraging,
    log_proposal_sd: Vec<f64>,
    total_accepted: Vec<usize>,
    welford_n: f64,
    welford_mean: Vec<f64>,
    welford_m2: Vec<f64>,
    welford_cov: Vec<f64>,
}

// ═══════════════════════════════════════════════════════════════════
// Main PGAS loop
// ═══════════════════════════════════════════════════════════════════

/// Whether the θ|X move runs NUTS (vs the MH-within-Gibbs fallback): NUTS is
/// requested and the compiler emitted gradient expressions. One predicate for
/// the sampler and for every diagnostic that keys a healthy band on the
/// kernel, so the two cannot disagree about which kernel ran.
pub fn nuts_active(use_nuts: bool, model: &CompiledModel) -> bool {
    use_nuts && model.model.transitions.iter().any(|t| !t.rate_grad.is_empty())
}

/// What a PGAS chain says about itself while it runs, beside its sweeps.
///
/// `run_pgas` prints none of these: it hands each to the caller's `on_event`
/// as it happens, and the caller decides how it is shown and labels it with
/// its chain: the library returns values and records findings, and does not
/// print. They arrive in the order the
/// chain reaches them, on the chain's own thread, and carry no number the
/// sampler does not already hold — emitting one consumes no randomness.
#[derive(Debug, Clone)]
pub enum PgasEvent {
    /// A fresh chain begins drawing its reference trajectory `X₀` by an
    /// unconditional SMC pass with `n_particles` particles.
    ReferenceStarting { n_particles: usize },
    /// `X₀` is drawn: its substep count, the first compartment's initial
    /// count, where it came from, and the wall time the draw took.
    ReferenceDrawn { n_substeps: usize, initial_first: i64, source: InitSource, seconds: f64 },
    /// A fresh `X₀`'s complete-data density at its own `θ₀`. `params` is every
    /// model parameter that has a slot, in declaration order, as the chain
    /// starts with it, for reading a non-finite density.
    ReferenceDensity { components: LogLikComponents, params: Vec<(String, f64)> },
    /// The chain's starting complete-data log-likelihood (fresh or resumed),
    /// with the model's transition and source-group counts for reading a
    /// non-finite one.
    InitialLoglik { components: LogLikComponents, n_transitions: usize, n_source_groups: usize },
    /// The `θ | X` move is NUTS, because the IR carries gradient expressions.
    NutsEnabled,
    /// `sweeps` CSMC-only sweeps run before the first parameter update.
    TrajectoryWarmupStarting { sweeps: usize },
    /// Every tenth trajectory warm-up sweep, numbered from 0.
    TrajectoryWarmupProgress { sweep: usize, of: usize, log_lik: f64 },
    /// The trajectory warm-up ended at this complete-data log-likelihood.
    TrajectoryWarmupDone { log_lik: f64 },
    /// NUTS estimated its mass matrix at `sweep`: each parameter's standard
    /// deviation on the transformed scale, and for a dense matrix the
    /// correlation of every pair `(i, j)` with `i < j`, in that order.
    MassMatrix { sweep: usize, sds: Vec<(String, f64)>, correlations: Option<Vec<(String, String, f64)>> },
    /// NUTS's step-size adaptation ended at `sweep` with this step size.
    NutsAdapted { sweep: usize, step_size: f64 },
    /// A chain that started at zero posterior density reached a finite one on
    /// its first trajectory update.
    RecoveredStart { log_lik: f64 },
    /// The last burn-in sweep: each parameter's adapted MH proposal SD and its
    /// acceptance over the sweeps so far, the sweep's trajectory renewal, and
    /// under NUTS the burn-in's tree-depth and divergence counts.
    BurnInEnd { proposals: Vec<ProposalAdapted>, trajectory_renewal: f64, nuts: Option<NutsBurnIn> },
    /// A CSMC sweep in which more than a tenth of the substeps drew their
    /// ancestor from the reference slot alone
    /// ([`CSMCDiagnostics::n_degenerate`] of [`CSMCDiagnostics::n_substeps`]).
    DegenerateAncestorSampling { n_degenerate: usize, n_substeps: usize },
    /// A CSMC sweep in which every one of `n_particles` particles scored zero
    /// observation density at `n_windows` of its `n_obs_substeps` observation
    /// substeps, the first at `first_substep` (time `t`). The sweep completed;
    /// [`CSMCDiagnostics::weight_collapse`] carries the same reading.
    WeightCollapse {
        n_particles: usize,
        n_windows: usize,
        n_obs_substeps: usize,
        first_substep: usize,
        t: f64,
        final_draw_fell_back: bool,
    },
}

/// What a finished CSMC sweep's diagnostics call for saying
/// ([`PgasEvent::DegenerateAncestorSampling`], [`PgasEvent::WeightCollapse`],
/// in that order). `reference` is the trajectory the sweep was conditioned on,
/// whose substep times date the first collapsed window. `run_pgas` calls it
/// after every CSMC sweep it runs, warm-up sweeps included.
pub fn csmc_events(
    diag: &CSMCDiagnostics,
    reference: &PGASTrajectory,
    n_particles: usize,
    n_obs_substeps: usize,
) -> Vec<PgasEvent> {
    let mut events = Vec::new();
    if diag.n_degenerate > 0 {
        let pct = diag.n_degenerate as f64 / diag.n_substeps as f64 * 100.0;
        if pct > 10.0 {
            events.push(PgasEvent::DegenerateAncestorSampling {
                n_degenerate: diag.n_degenerate,
                n_substeps: diag.n_substeps,
            });
        }
    }
    let wc = &diag.weight_collapse;
    if let Some(first) = wc.first_substep {
        events.push(PgasEvent::WeightCollapse {
            n_particles,
            n_windows: wc.n_windows,
            n_obs_substeps,
            first_substep: first,
            t: reference.substeps[first].t0,
            final_draw_fell_back: wc.final_draw_fell_back,
        });
    }
    events
}

/// One parameter's MH proposal at the end of burn-in ([`PgasEvent::BurnInEnd`]).
#[derive(Debug, Clone)]
pub struct ProposalAdapted {
    pub name: String,
    /// The proposal standard deviation on the transformed scale.
    pub sd: f64,
    /// Accepted moves over the sweeps run so far.
    pub acceptance: f64,
}

/// NUTS's burn-in counts ([`PgasEvent::BurnInEnd`]).
#[derive(Debug, Clone)]
pub struct NutsBurnIn {
    /// Sweeps whose tree reached `max_tree_depth`, of `sweeps`.
    pub n_max_treedepth: usize,
    pub sweeps: usize,
    pub max_tree_depth: usize,
    /// Divergent trajectories over the same sweeps.
    pub n_divergent: usize,
}

/// Run the PGAS Gibbs sampler.
///
/// Alternates between:
/// 1. θ | X, y — MH updates using exact complete-data log-likelihood
/// 2. X | θ, y — CSMC-AS to refresh the latent trajectory
///
/// Step 1 evaluates the exact log p(y,X|θ) — no PF, no estimation noise.
/// The surface is sharp (the complete-data density has a transition term at
/// every substep), so proposals are small, but the CSMC-AS in Step 2 shifts the mode by renewing
/// the trajectory X. The Gibbs alternation provides mixing: small θ steps
/// track the shifting mode.
///
/// # Errors
///
/// `SimError::NonFiniteChainStart` when the complete-data log-posterior at the
/// chain's starting pair (θ₀, X₀) is non-finite and is still non-finite after
/// the first Gibbs sweep. The chain is refused instead of sampled; the policy
/// and its reason are on that variant. Callers running several chains should
/// treat it as skip-this-chain, not as a failed fit; `cli/src/fit/pgas.rs` is
/// the reference handling.
///
/// Every other error ends the chain: a `Validation` refusal from the
/// preflights above, an error [`SimError::is_structural`] classes as
/// structural from a likelihood evaluation at a proposed θ, and any error
/// from a particle's step inside the conditional filter (`csmc_as`), which
/// propagates without being classified.
pub fn run_pgas(
    model: &CompiledModel,
    if2_params: &[EstimatedParam],
    priors: &[Prior],
    base_params: &[f64],
    config: &PGASConfig,
    observations: &[Observation],
    obs_model: &super::multi_stream_obs::MultiStreamObsModel,
    seed: u64,
    on_sweep: Option<&dyn Fn(usize, &PGASSweep, &PGASTrajectory)>,
    on_event: Option<&dyn Fn(PgasEvent)>,
    resume_from: Option<ChainResumeState>,
    config_hash: String,
) -> Result<PGASResult, SimError> {
    let scalar_plan = super::parameter_plan::ParameterPlan::scalar(if2_params);
    run_pgas_with_plan(
        model,
        if2_params,
        &scalar_plan,
        priors,
        base_params,
        config,
        observations,
        obs_model,
        seed,
        on_sweep,
        on_event,
        resume_from,
        config_hash,
    )
}

/// Run PGAS under `param_plan`. When `param_plan` has no joint blocks, runs
/// the scalar NUTS/MH path bit-identically; when joint reparameterization
/// blocks are present, NUTS pulls back the complete-data log-posterior
/// gradient through `C'(z) ⊙ (J^T a + r) + ∇_z Σ log|C'|` (including second
/// derivatives of `to_model`) and MH-within-Gibbs proposes in active `z`
/// coordinates with full joint Jacobian correction.
#[allow(clippy::too_many_arguments)]
pub fn run_pgas_with_plan(
    model: &CompiledModel,
    if2_params: &[EstimatedParam],
    param_plan: &super::parameter_plan::ParameterPlan,
    priors: &[Prior],
    base_params: &[f64],
    config: &PGASConfig,
    observations: &[Observation],
    obs_model: &super::multi_stream_obs::MultiStreamObsModel,
    seed: u64,
    on_sweep: Option<&dyn Fn(usize, &PGASSweep, &PGASTrajectory)>,
    on_event: Option<&dyn Fn(PgasEvent)>,
    resume_from: Option<ChainResumeState>,
    config_hash: String,
) -> Result<PGASResult, SimError> {
    let say = |e: PgasEvent| if let Some(f) = on_event { f(e) };
    refuse_joint_gamma_in_pgas(model)?;
    if param_plan.has_boxed_joint_target() {
        return Err(SimError::Validation(
            "PGAS does not support reparameterizations whose targets are boxed narrower than their kind's full range".into(),
        ));
    }
    let use_joint = param_plan.has_joint_blocks();
    let active_names = param_plan.active_names();
    let d = if2_params.len();
    assert_eq!(d, priors.len(), "priors must match if2_params length");
    assert_eq!(d, param_plan.n_active(), "param_plan active dimension must match if2_params");

    // PGAS does not support hierarchical priors. The NUTS gradient for a
    // hierarchical leaf is stubbed to -inf (see
    // `Prior::log_density_and_grad_z`), and the MH fallback's non-env
    // `log_density` is likewise -inf. A hierarchical prior therefore makes
    // the log-posterior -inf everywhere, silently freezing the chain at its
    // starting point (every NUTS step divergent, no MH proposal accepted)
    // rather than erroring — a frozen, warm-started posterior that looks
    // well-mixed. So it is refused; PMMH (`algorithm = pmmh`) supports
    // hierarchical priors.
    if let Some(i) = priors.iter().position(|p| matches!(p, Prior::Hierarchical(_))) {
        let pname = if2_params.get(i).map(|p| p.name.as_str()).unwrap_or("<unknown>");
        return Err(SimError::Validation(format!(
            "PGAS does not support hierarchical priors (parameter '{pname}'): the \
             NUTS gradient for hierarchical leaves is not yet implemented (Gate 3b), \
             so the chain would freeze at its starting point instead of mixing. Use \
             `algorithm = pmmh` for hierarchical models, or give '{pname}' a \
             non-hierarchical prior."
        )));
    }

    // A parameter the θ-move cannot score is refused, not sampled at its
    // prior. See `pgas_unscored`.
    crate::inference::pgas_unscored::refuse_unscored_parameters(model, if2_params)?;
    if let Some(last) = observations.last() {
        crate::effect_plan::refuse_data_past_end(model, last.time)?;
    }

    // The reference trajectory and the initial-state draw run on this rng,
    // sequentially on the chain thread, while the particle swarm runs on
    // rayon workers. Both must use the selected sampler or one sweep mixes two.
    let mut rng = StatefulRng::new(seed).with_binomial(config.binomial);
    let mut current_params = base_params.to_vec();
    let t_start = model.model.simulation.t_start;

    // The realized substep grid (uniform under Snap; window-tiled with shortened
    // remainders under Exact) and its obs→substep map — the one grid every
    // producer and density consumer tiles against.
    let grid = build_substep_grid(t_start, config.dt, observations, config.step_policy)?;
    let obs_at_substep = grid.obs_at_substep;
    // The effect plan every producer fires by (on the Grid clock, the substep
    // grid's own step). Built once: `refuse_unscored_parameters` above refuses
    // an estimated parameter in a schedule. Refuses an effect-bearing model on
    // a re-tiled (exact, off-grid) grid.
    let plan = pgas_effect_plan(model, &current_params, config.dt, &grid.steps)?;

    // Resume or fresh start
    let start_sweep;
    let trajectory;
    let current_transformed: Vec<f64>;
    // Where X₀ came from, on a fresh start; `None` on resume (the
    // restored trajectory was produced by an earlier call, which recorded its
    // own source). Reported on the result and carried into the chain-start
    // refusal so an initialization failure is never read as a claim about θ₀.
    let init_source: Option<InitSource>;

    // Whether this call begins a chain (vs continues one). The chain-start
    // refusal below applies only to a fresh start: a resumed θ already passed
    // the check once, and re-running it on the restored state would refuse a
    // chain that has been sampling happily. Same reasoning as PMMH's init-eval
    // guard, which is likewise skipped on resume (`cli/src/fit/pmmh.rs`).
    let is_fresh_start = resume_from.is_none();

    // Extract resume adaptation state (consumed separately from trajectory/params)
    let resume_nuts = resume_from.as_ref().map(|s| (
        s.mass_matrix.clone(), s.nuts_step_size,
        s.log_proposal_sd.clone(), s.total_accepted.clone(),
    ));
    let mut nuts_counts = resume_from.as_ref().map_or(NutsCounts::default(), |s| s.nuts_counts);

    if let Some(state) = resume_from {
        if state.plan_fingerprint != param_plan.fingerprint() {
            return Err(SimError::Validation(format!(
                "PGAS exact resume refused: saved reparameterization plan `{}` differs from current plan `{}`",
                state.plan_fingerprint,
                param_plan.fingerprint()
            )));
        }
        current_params.copy_from_slice(&state.params);
        trajectory = state.trajectory;
        start_sweep = state.completed_sweeps;
        init_source = None;

        if use_joint {
            if state.transformed.len() != d {
                return Err(SimError::Validation(format!(
                    "PGAS exact resume refused: saved active state length {} != current {}",
                    state.transformed.len(),
                    d
                )));
            }
            current_transformed = state.transformed;
            match param_plan
                .decode_model_only(&current_transformed, &mut current_params)
                .map_err(SimError::Validation)?
            {
                super::parameter_plan::DecodeOutcome::Valid(_) => {
                    param_plan
                        .check_round_trip(&current_transformed, &current_params)
                        .map_err(SimError::Validation)?;
                }
                super::parameter_plan::DecodeOutcome::OutOfBox { .. } => {
                    unreachable!("PGAS refuses boxed joint targets at entry")
                }
                super::parameter_plan::DecodeOutcome::CoordinateOverflow => {
                    return Err(SimError::Validation(
                        "PGAS exact resume refused: restored coordinates saturated float64 bounds".into(),
                    ));
                }
            }
        } else {
            current_transformed = restore_z_values(
                &state.param_names, &state.transformed, if2_params, &current_params,
            );

            // Enforce bounds on restored params
            for (i, spec) in if2_params.iter().enumerate() {
                let clamped = spec.from_transformed(current_transformed[i]);
                current_params[spec.index] = clamped;
            }
        }
    } else {
        // X₀ comes from an ordinary unconditional SMC pass at θ₀ — the
        // standard particle-Gibbs seeding (Andrieu, Doucet & Holenstein 2010
        // §4.5; Lindsten, Jordan & Schön 2014 §2.3) — not from a single forward
        // draw. A forward draw puts no weight on the observations, so on an
        // informative model it routinely lands where the observation model
        // scores −∞, and the conditional sweep is then asked to repair a
        // reference it has been conditioned on. That repair can fail: the
        // reference takes essentially the whole normalised weight in an early
        // window and the swarm becomes its own descendants.
        //
        // A chain whose pass fails falls back to the forward draw off this
        // same `rng`, which the pass does not consume, so the fallback is the
        // draw the chain would have made had the pass not run.
        //
        // A start exactly on a bound has no finite z; the fit refuses one
        // before it gets here.
        debug_assert!(!if2_params.iter().any(|p| p.transform.on_an_end(current_params[p.index])),
            "a PGAS chain started exactly on a bound");
        say(PgasEvent::ReferenceStarting { n_particles: config.n_particles });
        let init_t0 = std::time::Instant::now();
        let (init_traj, source) = super::pgas_init::initial_reference_trajectory(
            model, &current_params, &grid.steps, config.n_particles, config.dt,
            observations, obs_model, seed, &obs_at_substep, &plan, &mut rng,
        )?;
        trajectory = init_traj;
        let init_secs = init_t0.elapsed().as_secs_f64();
        say(PgasEvent::ReferenceDrawn {
            n_substeps: trajectory.substeps.len(),
            initial_first: trajectory.initial_counts.first().copied().unwrap_or(0),
            source: source.clone(),
            seconds: init_secs,
        });
        init_source = Some(source);
        current_transformed = if use_joint {
            param_plan.try_encode(&current_params).map_err(SimError::Validation)?
        } else {
            if2_params.iter()
                .map(|p| p.to_transformed(current_params[p.index]))
                .collect()
        };
        start_sweep = 0;

        // Sanity check: the trajectory's density at its own params, reported by
        // component because the failure modes differ. -inf in the *transition*
        // term is a step_one/density-evaluator disagreement (a real bug). -inf
        // in the *observation* term is "this starting point is incompatible
        // with the data" — common when a chain initialises with a `tau` (or
        // any hard model parameter) outside a feasible region.
        //
        // This block only explains; it does not decide. A non-finite total
        // here reappears in `current_ll` below (same trajectory, same params),
        // where the chain-start refusal turns it into a skipped chain.
        let sanity = complete_data_loglik(
            model, &trajectory, &current_params, observations,
            config.dt, obs_model, &obs_at_substep,
        )?;
        let params: Vec<(String, f64)> = model.model.parameters.iter()
            .filter_map(|p| model.param_index.get(p.name.as_str())
                .map(|&idx| (p.name.clone(), current_params[idx])))
            .collect();
        say(PgasEvent::ReferenceDensity { components: sanity, params });
    }

    // Adaptive proposal SDs via Robbins-Monro stochastic approximation.
    // Each parameter's log(proposal_sd) is nudged after every MH attempt
    // to target 44% acceptance (optimal for 1D MH, Roberts & Rosenthal 2001).
    // The adaptation rate c/√sweep decays to zero, so the proposal stabilizes.
    //
    // Initial scale: `PGAS_MWG_DEFAULT_STEP` in z for every parameter. It
    // reads no per-parameter setting; `rw_sd` is IF2's, PMMH's and MH's.
    // Robbins-Monro adaptation tunes it during burn-in whatever it starts at.
    const TARGET_ACCEPTANCE: f64 = 0.44;
    const ADAPT_C: f64 = 2.0; // adaptation speed (higher = faster convergence)
    let adapt_end = config.burn_in; // stop adapting at end of burn-in

    let log_proposal_sd: Vec<f64> =
        vec![crate::inference::types::PGAS_MWG_DEFAULT_STEP.ln(); if2_params.len()];

    // Initial complete-data log-likelihood (includes the initial-state density
    // of any declared `init {}` law)
    //
    // Same split-by-component diagnostic as the sanity check above —
    // distinguish a step_one/density mismatch (transition term) from a
    // data-vs-model incompatibility (observation term).
    let current_components = complete_data_loglik(
        model, &trajectory, &current_params, observations,
        config.dt, obs_model, &obs_at_substep,
    )?;
    let current_ll = current_components.total;
    say(PgasEvent::InitialLoglik {
        components: current_components.clone(),
        n_transitions: model.model.transitions.len(),
        n_source_groups: model.source_groups.len(),
    });

    // A start with zero posterior density is put on probation here and
    // refused at the end of the first sweep (`start_at_zero_density` below) if
    // it is still there.
    //
    // The quantity is the one the chain is actually sampled on: the
    // complete-data log-likelihood plus the log prior at θ₀ — the same
    // definition as the `log_posterior` column the trace writer emits
    // (`cli/src/fit/pgas.rs`), so a refusal names a number the user can find.
    // The transform Jacobian is deliberately excluded, matching that column;
    // `to_transformed` clamps into the declared support, so a start inside its
    // bounds cannot make the Jacobian the non-finite term.
    //
    // Why probation and not an immediate refusal. `−∞` at (θ₀, X₀) is usually
    // the observation term, and that term is a property of the pair, not of θ₀
    // alone: X₀ is one stochastic reference draw, and the X|θ,y move can — and
    // routinely does — replace it with a trajectory that explains the data at
    // the same θ₀. An immediate refusal would refuse chains that recover.
    //
    // Why one sweep is the line. After a complete Gibbs sweep the chain has had
    // every move the sampler offers. If it is still at `−∞`, θ makes no
    // progress while X stays where it is: the θ|X step scores each proposal
    // against the current X, so with both current and proposed at `−∞` the MH
    // ratio is NaN and rejects, and NUTS is worse — `log p = −∞` gives
    // `h0 = +∞`, so every doubling trips `(h_new − h0).abs() > delta_max` and
    // the tree stops at depth 0 (`nuts.rs`). Each later sweep is then an
    // independent retry of the same failed X-move at the same θ₀. That retry
    // is not impossible, so refusing after one sweep is a policy and not a
    // proof that the chain could never recover. What it guards against is a
    // chain that has not reached a state of finite posterior density: what
    // such a chain records is its starting point, not draws from a chain that
    // targets the posterior.
    //
    // Contrast with PMMH/ODE-MH, which keep their warn-and-continue: their
    // likelihood is marginal in X (the filter re-integrates it at every
    // proposal), so a different θ genuinely re-rolls the observation term and
    // the `+∞` escape is reachable.
    //
    // Deliberately not auto-resampled. A start drawn from the prior that lands
    // on an impossible region is information about the prior; silently
    // redrawing it would hide that.
    //
    // `Some(..)` carries the start's component breakdown — which term was
    // non-finite is the diagnosis (`observation` = a bad start; `transition` =
    // a step_one/density disagreement, i.e. a bug) — so the refusal can
    // report it after the probation sweep.
    let start_at_zero_density: Option<(f64, f64, f64, f64, f64)> = if is_fresh_start {
        let initial_log_prior: f64 = if2_params.iter().zip(priors.iter())
            .map(|(spec, prior)| {
                let theta = current_params[spec.index];
                prior.log_density(&spec.prior_point(spec.to_transformed(theta)))
            })
            .sum();
        let initial_log_posterior = current_ll + initial_log_prior;
        if initial_log_posterior.is_finite() {
            None
        } else {
            Some((
                initial_log_posterior,
                current_components.transition,
                current_components.observation,
                current_components.initial_state,
                initial_log_prior,
            ))
        }
    } else {
        None
    };

    // Check if gradients are available (compiler emitted rate_grad)
    let has_gradients = nuts_active(config.use_nuts, model);
    if has_gradients {
        say(PgasEvent::NutsEnabled);
    }

    // NUTS state — restored from resume or initialized fresh.
    let (nuts_mass_init, nuts_step_size_init, log_proposal_sd_restored,
         total_accepted_init) = if let Some((mass, ss, lpsd, ta)) = resume_nuts {
        (mass, ss, lpsd, ta)
    } else {
        (super::nuts::MassMatrix::identity(d), 0.1, log_proposal_sd, vec![0usize; d])
    };

    // On resume the chain's likelihood is `current_components` above:
    // `complete_data_loglik` at the restored (θ, X). The resume state carries
    // no saved likelihood; it is recomputed, never restored.
    let mut chain = ChainState {
        params: current_params.clone(),
        transformed: current_transformed.clone(),
        log_lik: current_components.total,
        trajectory: trajectory.clone(),
        nuts_mass: nuts_mass_init,
        nuts_step_size: nuts_step_size_init,
        nuts_dual_avg: super::nuts::DualAveraging::new(nuts_step_size_init, 0.80),
        log_proposal_sd: log_proposal_sd_restored,
        total_accepted: total_accepted_init,
        welford_n: 0.0,
        welford_mean: vec![0.0; d],
        welford_m2: vec![0.0; d],
        welford_cov: vec![0.0; d * d],
    };

    let mut sweeps = Vec::new();

    // `nuts_counts` (above) also counts post-burn-in sweeps alone, the counts
    // Stan reports: burn-in divergences are expected during step-size
    // adaptation.

    // The `DerivEntry::Unsupported` preflight.
    //
    // The obs/σ² gradients ride the compiler-emitted `*_grad` / `sigma_sq_grad`
    // maps, each entry classified `Grad | Unsupported{code}` by the autodiff pass
    // (the projection is inlined before differentiation, so a param reaching an
    // observation through a parametric `DerivedExpr` projection is already
    // classified in the argument's grad map — e.g. `qgam·prevalence` carries a
    // `Grad` and is admitted here).
    //
    // The invariant: a NUTS fit runs only if every estimated parameter reaching an
    // observation — through a projection or any likelihood argument, after
    // projection inlining — is covered by a `Grad`. An `Unsupported{code}` keyed by
    // an estimated param in any obs `*_grad` or `sigma_sq_grad` map is refused here,
    // at the `run_pgas` boundary (protecting every caller, not just the CLI
    // `if use_nuts` site), with the human message derived from `code`. This makes
    // `eval_emitted_grad`'s `Unsupported` branch unreachable-by-construction.
    //
    // NUTS is the only θ|X step that consumes the gradient (`has_gradients` gates
    // `complete_data_loglik_grad` in the sweep loop below); an MH-within-Gibbs
    // (`--no-nuts`) sweep never differentiates, so an Unsupported obs grad cannot
    // bias it — gate on `use_nuts`, matching the CLI `coeff_guard` site.
    if config.use_nuts {
        use std::collections::HashSet;

        let estimated: HashSet<&str> = if2_params.iter().map(|s| s.name.as_str()).collect();

        // The common gradient-coverage scan, shared with the ODE-NUTS gate:
        // every estimated parameter whose gradient the compiler could not emit for
        // a rate, obs argument, or σ² term, or that reaches a Binomial/BetaBinomial
        // `n`. It lives in `gradient_capability` so it protects every direct
        // `run_pgas` caller (tests, API), and so this and the ODE gate cannot
        // drift.
        let refused = crate::inference::gradient_capability::scan_unsupported_gradients(
            &model.model,
            &estimated,
        );

        if !refused.is_empty() {
            let details: Vec<String> = refused
                .iter()
                .map(|(p, code)| format!("`{}` {}", p, code.reason_message()))
                .collect();
            return Err(SimError::Validation(format!(
                "PGAS+NUTS cannot estimate parameter(s) whose gradient the compiler \
                 could not emit for a rate, observation, or overdispersion term — NUTS \
                 would sample against an incomplete (silently biased) gradient. Refused: \
                 {}. Estimate these with a gradient-free method (IF2 or PMMH), run PGAS \
                 with --no-nuts, or fix them (`[fixed.X]` in fit.toml).",
                details.join("; ")
            )));
        }
    }

    // Pre-resolve rate_grad indices once for the entire run (avoids O(n_params)
    // string scans per gradient term per substep in the NUTS hot path).
    // model_to_estimated[model_param_idx] = estimated_param_idx, or None if fixed.
    let rate_grads_for_run: Vec<crate::resolved_expr::ResolvedGradMap> = {
        let n_model_params = model.model.parameters.len();
        let mut model_to_estimated: Vec<Option<usize>> = vec![None; n_model_params];
        for (est_idx, spec) in if2_params.iter().enumerate() {
            model_to_estimated[spec.index] = Some(est_idx);
        }
        super::pgas_grad::resolve_rate_grad_for_run(
            &model.resolved.rate_grads_indexed,
            &model_to_estimated,
        )
    };

    // Inverse map: estimated_to_model[est_idx] = model_param_idx. Used by the
    // gamma-density and obs-density gradients to look up the compiler-emitted
    // `∂σ²/∂θ` and `∂arg/∂θ` maps (via the shared `eval_emitted_grad` seam).
    let estimated_to_model: Vec<usize> = if2_params.iter().map(|spec| spec.index).collect();

    // ── Trajectory warm-up: CSMC-only sweeps before parameter updates ──
    if config.trajectory_warmup > 0 && start_sweep == 0 {
        say(PgasEvent::TrajectoryWarmupStarting { sweeps: config.trajectory_warmup });
        for warmup_sweep in 0..config.trajectory_warmup {
            let csmc_seed = seed ^ ((warmup_sweep as u64).wrapping_mul(0x517cc1b727220a95));
            let (new_traj, diag) = csmc_as(
                model, &chain.params, observations, &chain.trajectory,
                config.n_particles, config.dt, obs_model,
                csmc_seed, &obs_at_substep, &plan, config.binomial,
                config.ancestor_sampling,
            )?;
            for e in csmc_events(&diag, &chain.trajectory, config.n_particles, obs_at_substep.len()) {
                say(e);
            }
            chain.trajectory = new_traj;
            chain.log_lik = complete_data_loglik(
                model, &chain.trajectory, &chain.params, observations,
                config.dt, obs_model, &obs_at_substep,
            )?.total;
            if warmup_sweep % 10 == 0 {
                say(PgasEvent::TrajectoryWarmupProgress {
                    sweep: warmup_sweep, of: config.trajectory_warmup, log_lik: chain.log_lik,
                });
            }
        }
        say(PgasEvent::TrajectoryWarmupDone { log_lik: chain.log_lik });
    }

    for sweep in start_sweep..config.n_sweeps {
        // Per-parameter accepted flags for this sweep.
        let mut accepted: Vec<bool> = vec![false; d];
        let mut nuts_diag = NutsSweepDiag::default();

        // Current proposal SDs (MH only)
        let proposal_sd: Vec<f64> = chain.log_proposal_sd.iter()
            .map(|&ls| ls.exp())
            .collect();

        // ── Step 1: Update θ | X, y ──
        if has_gradients {
            let chain_traj = &chain.trajectory;

            // `nuts_step` takes a plain `(f64, Vec<f64>)` target, so a failed
            // gradient evaluation can only be scored inside the closure. A
            // θ-dependent failure is a −∞ point the sampler rejects (the verdict
            // of `theta_proposal_score`, via `SimError::is_structural`). A
            // structural one is an error the caller must stop on: scored −∞, it
            // would be rejected one proposal at a time and the chain would exit
            // 0 with a frozen posterior. It is recorded here and propagated out
            // of `run_pgas` below.
            let structural_failure: std::cell::RefCell<Option<SimError>> =
                std::cell::RefCell::new(None);

            let log_prob_and_grad = |z: &[f64]| -> (f64, Vec<f64>) {
                let mut params = chain.params.clone();
                if use_joint {
                    let mapped = match param_plan.decode_checked(z, &mut params) {
                        Ok(super::parameter_plan::DecodeOutcome::Valid(m)) => m,
                        Ok(super::parameter_plan::DecodeOutcome::CoordinateOverflow) => {
                            return (f64::NEG_INFINITY, vec![0.0; d]);
                        }
                        Ok(super::parameter_plan::DecodeOutcome::OutOfBox { .. }) => {
                            unreachable!("PGAS refuses boxed joint targets at entry")
                        }
                        Err(msg) => {
                            structural_failure
                                .borrow_mut()
                                .get_or_insert(SimError::Validation(msg));
                            return (f64::NEG_INFINITY, vec![0.0; d]);
                        }
                    };
                    let (ll, ll_grad_theta) = match super::pgas_grad::complete_data_loglik_grad(
                        model, chain_traj, &params, observations,
                        config.dt, obs_model,
                        d, &rate_grads_for_run, &obs_at_substep,
                        &estimated_to_model,
                    ) {
                        Ok(r) => r,
                        Err(e) if e.is_structural() => {
                            structural_failure.borrow_mut().get_or_insert(e);
                            return (f64::NEG_INFINITY, vec![0.0; d]);
                        }
                        Err(e) => {
                            log::debug!("pgas: NUTS gradient evaluation failed at a θ; scoring −∞: {e}");
                            return (f64::NEG_INFINITY, vec![0.0; d]);
                        }
                    };

                    // Accumulate model-scale log-posterior and model-scale gradient
                    // a = ∇_θ (ℓ(θ) + b(θ)), then pull back through the joint map:
                    //   g_z = C'(z) ⊙ (J^T a + r) + ∇_z Σ log|C_i'(z_i)|
                    let mut log_p = ll + mapped.log_det_constraint + mapped.log_det_joint;
                    let mut grad_theta = ll_grad_theta;
                    for i in 0..d {
                        let (prior_val, prior_grad_theta) =
                            priors[i].log_density_and_grad_theta(params[if2_params[i].index]);
                        log_p += prior_val;
                        grad_theta[i] += prior_grad_theta;
                    }
                    if !log_p.is_finite() || !grad_theta.iter().all(|g| g.is_finite()) {
                        return (f64::NEG_INFINITY, vec![0.0; d]);
                    }
                    let grad_z = match param_plan.pullback(z, &grad_theta, true) {
                        Ok(g) if g.iter().all(|x| x.is_finite()) => g,
                        Ok(g) => {
                            structural_failure.borrow_mut().get_or_insert(SimError::Validation(
                                format!("reparameterization pullback produced non-finite gradient: {g:?}"),
                            ));
                            return (f64::NEG_INFINITY, vec![0.0; d]);
                        }
                        Err(msg) => {
                            structural_failure
                                .borrow_mut()
                                .get_or_insert(SimError::Validation(msg));
                            return (f64::NEG_INFINITY, vec![0.0; d]);
                        }
                    };
                    return (log_p, grad_z);
                }

                for (i, spec) in if2_params.iter().enumerate() {
                    params[spec.index] = spec.from_transformed(z[i]);
                }

                let (ll, ll_grad_theta) = match super::pgas_grad::complete_data_loglik_grad(
                    model, chain_traj, &params, observations,
                    config.dt, obs_model,
                    d, &rate_grads_for_run, &obs_at_substep,
                    &estimated_to_model,
                ) {
                    Ok(r) => r,
                    Err(e) if e.is_structural() => {
                        structural_failure.borrow_mut().get_or_insert(e);
                        return (f64::NEG_INFINITY, vec![0.0; d]);
                    }
                    Err(e) => {
                        log::debug!("pgas: NUTS gradient evaluation failed at a θ; scoring −∞: {e}");
                        return (f64::NEG_INFINITY, vec![0.0; d]);
                    }
                };

                // `ll` is the complete-data log-likelihood
                // log p(x|θ) + log p(y|x,θ); NUTS and the MH branch below
                // target the same law.
                let mut log_p = ll;
                let mut grad_z = vec![0.0; d];

                for i in 0..d {
                    let dtheta_dz = if2_params[i].transform_deriv(z[i]);

                    // LL gradient: chain rule θ → z
                    grad_z[i] += ll_grad_theta[i] * dtheta_dz;

                    // Prior
                    let (prior_val, prior_grad_z) = priors[i].log_density_and_grad_z(
                        &if2_params[i].prior_point(z[i]), dtheta_dz,
                    );
                    log_p += prior_val;
                    grad_z[i] += prior_grad_z;

                    // Jacobian
                    log_p += if2_params[i].log_jacobian(z[i]);
                    grad_z[i] += if2_params[i].jacobian_grad(z[i]);
                }

                (log_p, grad_z)
            };

            let (init_log_p, init_grad) = log_prob_and_grad(&chain.transformed);
            if let Some(e) = structural_failure.borrow_mut().take() {
                return Err(e);
            }

            let nuts_config = super::nuts::NUTSConfig {
                max_tree_depth: config.max_tree_depth,
                step_size: chain.nuts_step_size,
                mass_matrix: chain.nuts_mass.clone(),
            };

            let result = super::nuts::nuts_step(
                &chain.transformed, init_log_p, &init_grad,
                &nuts_config, &log_prob_and_grad, &mut rng,
            );
            if let Some(e) = structural_failure.borrow_mut().take() {
                return Err(e);
            }

            if result.accepted {
                chain.transformed.copy_from_slice(&result.params);
                if use_joint {
                    match param_plan
                        .decode_model_only(&chain.transformed, &mut chain.params)
                        .map_err(SimError::Validation)?
                    {
                        super::parameter_plan::DecodeOutcome::Valid(_) => {
                            param_plan
                                .check_round_trip(&chain.transformed, &chain.params)
                                .map_err(SimError::Validation)?;
                        }
                        super::parameter_plan::DecodeOutcome::OutOfBox { .. } => {
                            unreachable!("PGAS refuses boxed joint targets at entry")
                        }
                        super::parameter_plan::DecodeOutcome::CoordinateOverflow => {
                            return Err(SimError::Validation(
                                "PGAS/NUTS accepted coordinates that saturated float64 bounds".into(),
                            ));
                        }
                    }
                } else {
                    for (i, spec) in if2_params.iter().enumerate() {
                        chain.params[spec.index] = spec.from_transformed(chain.transformed[i]);
                    }
                }
                accepted.fill(true);
                for t in &mut chain.total_accepted { *t += 1; }
            }
            // Per-sweep NUTS telemetry for the trace.
            // `nuts_config.step_size` is the step actually used this
            // sweep (the dual-averaging update below mutates the chain's
            // step_size only afterwards).
            nuts_diag = NutsSweepDiag {
                tree_depth: result.tree_depth,
                n_leapfrog: result.n_leapfrog,
                step_size: nuts_config.step_size,
                accept_stat: result.mean_accept_prob,
                n_divergent: usize::from(result.divergent),
                energy: result.energy,
            };
            if result.tree_depth >= config.max_tree_depth {
                nuts_counts.n_max_treedepth += 1;
                if sweep >= config.burn_in {
                    nuts_counts.n_max_treedepth_post_burn += 1;
                }
            }
            if result.divergent {
                nuts_counts.n_divergent += 1;
                if sweep >= config.burn_in {
                    nuts_counts.n_divergent_post_burn += 1;
                }
            }

            // Two-phase adaptation
            let mass_adapt_end = (adapt_end as f64 * 0.7) as usize;

            if sweep < mass_adapt_end {
                chain.nuts_step_size = chain.nuts_dual_avg.update(result.mean_accept_prob);

                chain.welford_n += 1.0;
                let old_mean = chain.welford_mean.clone();
                for i in 0..d {
                    let delta = chain.transformed[i] - chain.welford_mean[i];
                    chain.welford_mean[i] += delta / chain.welford_n;
                    let delta2 = chain.transformed[i] - chain.welford_mean[i];
                    chain.welford_m2[i] += delta * delta2;
                }
                for i in 0..d {
                    for j in 0..d {
                        chain.welford_cov[i * d + j] +=
                            (chain.transformed[i] - old_mean[i])
                            * (chain.transformed[j] - chain.welford_mean[j]);
                    }
                }
            } else if sweep == mass_adapt_end {
                if chain.welford_n > 10.0 {
                    if config.dense_mass {
                        let mut cov = vec![0.0; d * d];
                        for i in 0..d {
                            for j in 0..d {
                                cov[i * d + j] = chain.welford_cov[i * d + j] / (chain.welford_n - 1.0);
                            }
                        }
                        chain.nuts_mass = super::nuts::MassMatrix::dense_from_covariance(&cov, d);
                        let sds = active_names.iter().enumerate()
                            .map(|(i, name)| (name.clone(), (cov[i * d + i]).max(1e-10).sqrt()))
                            .collect();
                        let mut correlations = Vec::new();
                        for i in 0..d {
                            for j in (i+1)..d {
                                let r = cov[i * d + j]
                                    / (cov[i * d + i].max(1e-10).sqrt() * cov[j * d + j].max(1e-10).sqrt());
                                correlations.push((active_names[i].clone(), active_names[j].clone(), r));
                            }
                        }
                        say(PgasEvent::MassMatrix { sweep, sds, correlations: Some(correlations) });
                    } else {
                        let variances: Vec<f64> = (0..d).map(|i|
                            (chain.welford_m2[i] / (chain.welford_n - 1.0)).max(1e-10)
                        ).collect();
                        say(PgasEvent::MassMatrix {
                            sweep,
                            sds: active_names.iter().enumerate()
                                .map(|(i, name)| (name.clone(), variances[i].sqrt()))
                                .collect(),
                            correlations: None,
                        });
                        chain.nuts_mass = super::nuts::MassMatrix::diagonal(variances);
                    }
                }
                chain.nuts_step_size = 0.1;
                chain.nuts_dual_avg = super::nuts::DualAveraging::new(chain.nuts_step_size, 0.80);
            } else if sweep < adapt_end {
                chain.nuts_step_size = chain.nuts_dual_avg.update(result.mean_accept_prob);
            } else if sweep == adapt_end {
                chain.nuts_step_size = chain.nuts_dual_avg.final_step_size();
                say(PgasEvent::NutsAdapted { sweep, step_size: chain.nuts_step_size });
            }
        } else if use_joint {
            // MH-within-Gibbs under a joint reparameterization plan: propose
            // one active coordinate at a time with full joint Jacobian correction.
            // Any map fault on the current point or a proposal halts the fit.
            let mut curr_tmp = chain.params.clone();
            let mut curr_log_det = match param_plan
                .decode_checked(&chain.transformed, &mut curr_tmp)
                .map_err(SimError::Validation)?
            {
                super::parameter_plan::DecodeOutcome::Valid(m) => {
                    m.log_det_constraint + m.log_det_joint
                }
                super::parameter_plan::DecodeOutcome::OutOfBox { .. } => {
                    unreachable!("PGAS refuses boxed joint targets at entry")
                }
                super::parameter_plan::DecodeOutcome::CoordinateOverflow => {
                    return Err(SimError::Validation(
                        "PGAS current state coordinates saturated float64 bounds".into(),
                    ));
                }
            };
            let mut curr_log_prior: f64 = param_plan
                .prior_points_at(&chain.transformed, &chain.params)
                .iter()
                .zip(priors.iter())
                .map(|(pt, p)| p.log_density(pt))
                .sum();
            for i in 0..d {
                let mut z_prop = chain.transformed.clone();
                z_prop[i] += proposal_sd[i] * rng.normal();
                let mut proposed_params = chain.params.clone();
                match param_plan
                    .decode_checked(&z_prop, &mut proposed_params)
                    .map_err(SimError::Validation)?
                {
                    super::parameter_plan::DecodeOutcome::Valid(prop_mapped) => {
                        let proposed = theta_proposal_score(complete_data_loglik(
                            model, &chain.trajectory, &proposed_params, observations,
                            config.dt, obs_model, &obs_at_substep,
                        ))?;
                        let prop_log_prior: f64 = param_plan
                            .prior_points_at(&z_prop, &proposed_params)
                            .iter()
                            .zip(priors.iter())
                            .map(|(pt, p)| p.log_density(pt))
                            .sum();
                        let prop_log_det =
                            prop_mapped.log_det_constraint + prop_mapped.log_det_joint;
                        let log_alpha = (proposed - chain.log_lik)
                            + (prop_log_prior - curr_log_prior)
                            + (prop_log_det - curr_log_det);
                        if crate::inference::mh_accept(log_alpha, rng.uniform().ln()) {
                            param_plan
                                .check_round_trip(&z_prop, &proposed_params)
                                .map_err(SimError::Validation)?;
                            chain.params = proposed_params;
                            chain.transformed = z_prop;
                            chain.log_lik = proposed;
                            curr_log_prior = prop_log_prior;
                            curr_log_det = prop_log_det;
                            accepted[i] = true;
                            chain.total_accepted[i] += 1;
                        }
                    }
                    super::parameter_plan::DecodeOutcome::CoordinateOverflow => {
                        // Extreme proposal saturated float64 bounds — zero density, reject.
                    }
                    super::parameter_plan::DecodeOutcome::OutOfBox { .. } => {
                        unreachable!("PGAS refuses boxed joint targets at entry")
                    }
                }
                if sweep < adapt_end {
                    let gamma_rm = ADAPT_C / (1.0 + sweep as f64).sqrt();
                    let acc_indicator = if accepted[i] { 1.0 } else { 0.0 };
                    chain.log_proposal_sd[i] += gamma_rm * (acc_indicator - TARGET_ACCEPTANCE);
                    chain.log_proposal_sd[i] = chain.log_proposal_sd[i].clamp(-20.0, 5.0);
                }
            }
        } else {
            // MH-within-Gibbs: one-at-a-time random walk proposals
            for i in 0..d {
                let spec = &if2_params[i];
                let z_old = chain.transformed[i];
                let z_new = z_old + proposal_sd[i] * rng.normal();
                let theta_new = spec.from_transformed(z_new);

                let mut proposed_params = chain.params.clone();
                proposed_params[spec.index] = theta_new;

                // A failed evaluation at a proposed θ is a rejected proposal
                // (−∞ ⇒ log α = −∞ or NaN ⇒ `mh_accept` below rejects), not a
                // dead chain. Only a structural failure propagates — see
                // `theta_proposal_score`.
                let proposed = theta_proposal_score(complete_data_loglik(
                    model, &chain.trajectory, &proposed_params, observations,
                    config.dt, obs_model, &obs_at_substep,
                ))?;

                let proposed_log_prior_i = priors[i].log_density(&spec.prior_point(z_new));
                let current_log_prior_i = priors[i].log_density(&spec.prior_point(z_old));
                let proposed_log_jac_i = spec.log_jacobian(z_new);
                let current_log_jac_i = spec.log_jacobian(z_old);

                // The likelihood part of the ratio is the complete-data
                // log-likelihood at the proposed θ less the current one;
                // prior and Jacobian ride alongside.
                let log_alpha = (proposed - chain.log_lik)
                              + (proposed_log_prior_i - current_log_prior_i)
                              + (proposed_log_jac_i - current_log_jac_i);

                // `mh_accept`, not an inline `is_finite()` guard. Such a guard
                // uniquely mis-rejects `log_alpha = +∞`, which is the
                // acceptance ratio of the one move that matters when a
                // chain sits at `ll = −∞`: a proposal to a finite θ, whose
                // true Metropolis probability is 1. Rejecting it would freeze
                // the parameter block for the rest of the run.
                //
                // That state is reachable mid-run. The chain-start
                // refusal above rules out only sweep 0: a chain
                // that starts finite can still walk into a `−∞` region
                // later — a CSMC refresh can hand it a trajectory whose
                // observation term is `−∞` at the current θ — and from
                // there the `+∞` escape is the only move out.
                if crate::inference::mh_accept(log_alpha, rng.uniform().ln()) {
                    chain.params[spec.index] = theta_new;
                    chain.transformed[i] = z_new;
                    chain.log_lik = proposed;
                    accepted[i] = true;
                    chain.total_accepted[i] += 1;
                }

                // Robbins-Monro adaptation
                if sweep < adapt_end {
                    let gamma_rm = ADAPT_C / (1.0 + sweep as f64).sqrt();
                    let acc_indicator = if accepted[i] { 1.0 } else { 0.0 };
                    chain.log_proposal_sd[i] += gamma_rm * (acc_indicator - TARGET_ACCEPTANCE);
                    chain.log_proposal_sd[i] = chain.log_proposal_sd[i].clamp(-20.0, 5.0);
                }
            }
        }

        // ── Step 2: Update X | θ, y via CSMC-AS ──
        // Multiple CSMC sweeps per NUTS step improve trajectory convergence
        // on long time series where ancestor sampling is the bottleneck.
        let mut csmc_diag = CSMCDiagnostics {
            trajectory_renewal: 0.0, renewal_by_bin: [f64::NAN; RENEWAL_BINS],
            n_degenerate: 0, n_resampled: 0, n_as_skipped_no_resample: 0, n_substeps: 0,
            n_as_proposed: 0, n_as_accepted: 0,
            as_accept_by_bin: [f64::NAN; RENEWAL_BINS],
            as_logalpha_median: f64::NAN, as_logalpha_near: f64::NAN,
            n_as_logalpha: 0,
            n_as_refused_inadmissible: 0,
            weight_collapse: WeightCollapse::none(config.n_particles),
            as_finite_frac: f64::NAN, as_admissible_frac: f64::NAN,
            as_ess_pre: f64::NAN, as_ess_post: f64::NAN, n_as_starved: 0,
        };
        for csmc_rep in 0..config.csmc_sweeps_per_nuts {
            let csmc_seed = seed ^ ((sweep as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15))
                ^ (csmc_rep as u64).wrapping_mul(0xa2ce44bbfe0cf6d5);
            let (new_trajectory, diag) = csmc_as(
                model, &chain.params, observations, &chain.trajectory,
                config.n_particles, config.dt, obs_model,
                csmc_seed, &obs_at_substep, &plan, config.binomial,
                config.ancestor_sampling,
            )?;
            for e in csmc_events(&diag, &chain.trajectory, config.n_particles, obs_at_substep.len()) {
                say(e);
            }
            chain.trajectory = new_trajectory;
            csmc_diag = diag;
        }

        // Recompute the complete-data LL at the new (θ, X): the θ-move reads
        // the total, the trace its components.
        let ll_components = complete_data_loglik(
            model, &chain.trajectory, &chain.params, observations,
            config.dt, obs_model, &obs_at_substep,
        )?;
        chain.log_lik = ll_components.total;

        // End of probation. The chain started at zero posterior density and
        // has had one complete Gibbs sweep — a θ|X move and the X|θ,y move
        // that is the only one able to rescue such a start. If it has not
        // reached finite density, refuse the chain here: the reasoning is at
        // `start_at_zero_density`'s definition.
        //
        // Placed before the callback and the draw recorder, so a refused chain
        // leaves no trace row, no retained draw, and no saved trajectory —
        // nothing for a downstream number to pick up.
        //
        // `complete_data_loglik` reports a `−∞` total whenever any term is
        // non-finite, so this holds whether the zero came from the observation
        // or the process density.
        if let Some((log_posterior, transition, observation, ivp, log_prior)) =
            start_at_zero_density
        {
            if sweep == start_sweep {
                let chain_log_prior: f64 = if2_params.iter().zip(priors.iter())
                    .map(|(spec, prior)| {
                        let theta = chain.params[spec.index];
                        prior.log_density(&spec.prior_point(spec.to_transformed(theta)))
                    })
                    .sum();
                if !(chain.log_lik + chain_log_prior).is_finite() {
                    return Err(SimError::NonFiniteChainStart {
                        log_posterior, transition, observation, ivp, log_prior,
                        // A refusal on a chain whose unconditional pass
                        // succeeded is a different finding from one whose pass
                        // failed, and only the latter is an initialization
                        // failure. `is_fresh_start` is the guard on
                        // `start_at_zero_density`, so this arm is unreachable on
                        // resume and the `unwrap_or` never fires in practice.
                        init: init_source.clone()
                            .unwrap_or(InitSource::UnconditionalFilter),
                    });
                }
                say(PgasEvent::RecoveredStart { log_lik: chain.log_lik });
            }
        }

        // ── Output ──
        // Log adapted proposal SDs at end of burn-in
        if sweep + 1 == adapt_end {
            say(PgasEvent::BurnInEnd {
                proposals: if2_params.iter().enumerate()
                    .map(|(i, spec)| ProposalAdapted {
                        name: spec.name.clone(),
                        sd: chain.log_proposal_sd[i].exp(),
                        acceptance: chain.total_accepted[i] as f64 / (sweep + 1) as f64,
                    })
                    .collect(),
                trajectory_renewal: csmc_diag.trajectory_renewal,
                // NUTS diagnostics (Stan-style warnings)
                nuts: has_gradients.then_some(NutsBurnIn {
                    n_max_treedepth: nuts_counts.n_max_treedepth,
                    sweeps: sweep + 1,
                    max_tree_depth: config.max_tree_depth,
                    n_divergent: nuts_counts.n_divergent,
                }),
            });
        }

        let proposal_sds: Vec<f64> = chain.log_proposal_sd.iter()
            .map(|&ls| ls.exp())
            .collect();

        let sweep_result = PGASSweep {
            sweep,
            params: chain.params.clone(),
            log_complete_data_ll: chain.log_lik,
            accepted,
            csmc_diag,
            proposal_sds,
            transition_ll: ll_components.transition,
            obs_ll: ll_components.observation,
            obs_ll_per_stream: ll_components.observation_per_stream,
            initial_state_ll: ll_components.initial_state,
            nuts: nuts_diag,
        };

        if let Some(cb) = on_sweep {
            cb(sweep, &sweep_result, &chain.trajectory);
        }

        // Record (respecting burn-in and thinning)
        if sweep >= config.burn_in && (sweep - config.burn_in).is_multiple_of(config.thin) {
            sweeps.push(sweep_result);
        }
    }

    let acceptance_rates: Vec<f64> = chain.total_accepted.iter()
        .map(|&n| n as f64 / config.n_sweeps as f64)
        .collect();

    let resume_state = ChainResumeState {
        config_hash,
        completed_sweeps: config.n_sweeps,
        params: chain.params.clone(),
        transformed: chain.transformed.clone(),
        param_names: active_names,
        plan_fingerprint: param_plan.fingerprint(),
        trajectory: chain.trajectory.clone(),
        mass_matrix: chain.nuts_mass.clone(),
        nuts_step_size: chain.nuts_step_size,
        log_proposal_sd: chain.log_proposal_sd.clone(),
        total_accepted: chain.total_accepted.clone(),
        nuts_counts,
    };

    Ok(PGASResult {
        sweeps,
        final_trajectory: chain.trajectory.clone(),
        acceptance_rates,
        resume_state,
        n_divergent_total: nuts_counts.n_divergent,
        n_divergent_post_burn: nuts_counts.n_divergent_post_burn,
        n_max_treedepth_total: nuts_counts.n_max_treedepth,
        n_max_treedepth_post_burn: nuts_counts.n_max_treedepth_post_burn,
        init_source,
    })
}

#[cfg(test)]
mod grid_tests {
    //! Unit tests for [`build_substep_grid`] — the realized-grid + obs-map
    //! contract every exact-PGAS producer tiles against.
    use super::*;

    /// gh#264: an ancestor-sampling join leaves the raw `counts_after` sequence
    /// discontinuous (`S` jumps up — backflow). `coherent_counts_after` must
    /// chain the offset-free net deltas into a single continuous, monotone,
    /// flow-reconciling path.
    #[test]
    fn coherent_counts_after_removes_as_join_backflow() {
        // 2 compartments [S, E]; one transition S->E (flow index 0).
        let mk = |cb: [i64; 2], ca: [i64; 2], inf: u64| SubstepRecord {
            counts_before: cb.to_vec(),
            counts_after: ca.to_vec(),
            flows: vec![inf],
            gammas: vec![],
            t0: 0.0,
            dt_substep: 1.0,
        };
        // substeps 0,1 coherent; substep 2 is an AS join whose `counts_before`
        // is offset HIGH (the reference's own state from a different prefix),
        // so the RAW counts_after jumps S upward.
        let traj = PGASTrajectory {
            initial_counts: vec![100, 0],
            substeps: vec![
                mk([100, 0], [90, 10], 10),
                mk([90, 10], [85, 15], 5),
                mk([200, 0], [192, 8], 8), // join: counts_before != prev counts_after
            ],
        };

        // The raw counts_after exhibits the bug (S non-monotone: 90, 85, 192).
        let raw_s: Vec<i64> = traj.substeps.iter().map(|r| r.counts_after[0]).collect();
        assert!(raw_s.windows(2).any(|w| w[1] > w[0]),
            "raw counts_after must show the backflow, got {raw_s:?}");

        let coh = traj.coherent_counts_after().unwrap();
        let coh_s: Vec<i64> = coh.iter().map(|st| st[0]).collect();
        assert_eq!(coh_s, vec![90, 85, 77]);
        // Monotone non-increasing (S only leaves via infection).
        assert!(coh_s.windows(2).all(|w| w[1] <= w[0]),
            "coherent S must be monotone non-increasing, got {coh_s:?}");
        // Flow reconciliation: S[s-1] - S[s] == infection flow at s.
        let mut prev = traj.substeps[0].counts_before[0];
        for (s, st) in coh.iter().enumerate() {
            assert_eq!(prev - st[0], traj.substeps[s].flows[0] as i64,
                "substep {s}: S drop must equal infection flow");
            prev = st[0];
        }
        // A join-free trajectory is reproduced exactly.
        let coherent_only = PGASTrajectory {
            initial_counts: vec![100, 0],
            substeps: vec![mk([100, 0], [90, 10], 10), mk([90, 10], [85, 15], 5)],
        };
        let c = coherent_only.coherent_counts_after().unwrap();
        assert_eq!(c, vec![vec![90, 10], vec![85, 15]]);
    }

    /// The `SubstepRecord → Snapshot` adapter must (a) use the coherent
    /// net-delta path for counts, (b) stamp each snapshot at `t0 + dt_substep`,
    /// (c) carry the per-substep flows, and (d) compute `inc_<stream>` as the
    /// `FlowSum` projection of THOSE FLOWS — never a finite-difference of
    /// counts. This last point is the gh#48 / #264 correctness requirement.
    #[test]
    fn to_trajectory_projects_incidence_from_flows_not_count_diff() {
        // 2 compartments [S, I]; one transition S->I (flow index 0) plus a
        // second transition I->R (flow index 1) so the incidence stream sums a
        // SUBSET of flows (index 0 only) — proving it reads the projection's
        // flow set, not a count delta.
        let mk = |cb: [i64; 2], ca: [i64; 2], inf: u64, rec: u64, t0: f64, dt: f64| {
            SubstepRecord {
                counts_before: cb.to_vec(),
                counts_after: ca.to_vec(),
                flows: vec![inf, rec],
                gammas: vec![],
                t0,
                dt_substep: dt,
            }
        };
        let traj = PGASTrajectory {
            initial_counts: vec![100, 0],
            // off-grid times: t0 not a clean s*dt, to catch a recompute-from-s bug.
            substeps: vec![
                mk([100, 0], [90, 10], 10, 0, 0.0, 1.0),
                mk([90, 10], [85, 12], 5, 3, 1.0, 0.5), // dt_substep 0.5 → end 1.5
            ],
        };

        // Incidence stream "cases" sums flow index 0 (infection) only.
        let inc_streams = vec![("cases".to_string(), vec![0usize])];
        let (out, incidence) = traj.to_trajectory(&inc_streams).unwrap();

        // Row 0 is the initial-condition row at t_start (gh#270): the path's
        // anchor state with zeroed flows. The two substep rows follow.
        let coh = traj.coherent_counts_after().unwrap();
        assert_eq!(out.snapshots.len(), 3);
        // (a) initial row = counts_before[0] at t0, zero flows / zero incidence.
        assert_eq!(out.snapshots[0].t, 0.0);
        assert_eq!(out.snapshots[0].int_state.counts, vec![100, 0]);
        assert_eq!(out.snapshots[0].flows.as_int(), &[0, 0]);
        // (a') substep rows' counts == coherent_counts_after.
        for (s, snap) in out.snapshots[1..].iter().enumerate() {
            assert_eq!(snap.int_state.counts, coh[s], "snapshot {s} counts");
        }
        // (b) substep times stamped at t0 + dt_substep.
        assert_eq!(out.snapshots[1].t, 1.0);
        assert_eq!(out.snapshots[2].t, 1.5);
        // (c) flows ride through.
        assert_eq!(out.snapshots[1].flows.as_int(), &[10, 0]);
        assert_eq!(out.snapshots[2].flows.as_int(), &[5, 3]);
        // (d) inc_cases == Σ_{i∈{0}} substep.flows[i] = the infection flow per
        // substep — NOT a count diff (which would be coh S drop: also 10 then 5
        // here, so to disambiguate we use the SUBSET: recovery flow is excluded).
        // The initial row contributes a leading zero, keeping incidence aligned
        // 1:1 with the snapshots.
        assert_eq!(incidence.len(), 3);
        assert_eq!(incidence[0], vec![0.0]);
        assert_eq!(incidence[1], vec![10.0]);
        assert_eq!(incidence[2], vec![5.0]);
        // The projection summed ONLY flow 0; had it summed all flows it would be
        // 10 then 8 (5+3). Confirm it didn't.
        assert_ne!(incidence[2], vec![8.0]);
    }

    /// No incidence streams ⇒ empty incidence sidecar (writer emits no `inc_*`).
    #[test]
    fn to_trajectory_empty_incidence_when_no_streams() {
        let traj = PGASTrajectory {
            initial_counts: vec![100],
            substeps: vec![SubstepRecord {
                counts_before: vec![100],
                counts_after: vec![90],
                flows: vec![10],
                gammas: vec![],
                t0: 0.0,
                dt_substep: 1.0,
            }],
        };
        let (out, incidence) = traj.to_trajectory(&[]).unwrap();
        // One substep ⇒ initial-condition row (t_start) + the substep's end row.
        assert_eq!(out.snapshots.len(), 2);
        assert_eq!(out.snapshots[0].int_state.counts, vec![100]); // S₀
        assert_eq!(out.snapshots[1].int_state.counts, vec![90]);
        assert!(incidence.is_empty());
    }

    // gh#270 RED reproduction: the saved path must include its t_start initial
    // row so the seed stratum reconciles `Σ flow_infection == S₀ − S_final`.
    #[test]
    fn gh270_seed_stratum_flow_reconciles_with_s_depletion() {
        // SEIRD-like seed: S starts at N0-I0; first substep has infection flows
        // (I0 > 0 ⇒ flow_infection[0] > 0). S leaves ONLY via infection.
        let mk = |cb: [i64; 2], ca: [i64; 2], inf: u64| SubstepRecord {
            counts_before: cb.to_vec(),
            counts_after: ca.to_vec(),
            flows: vec![inf],
            gammas: vec![],
            t0: 0.0,
            dt_substep: 1.0,
        };
        let traj = PGASTrajectory {
            initial_counts: vec![1000, 13],
            substeps: vec![
                mk([1000, 13], [994, 19], 6), // first substep: 6 infections
                mk([994, 19], [990, 22], 4),
                mk([990, 22], [988, 23], 2),
            ],
        };
        let (out, _) = traj.to_trajectory(&[]).unwrap();
        let s: Vec<i64> = out.snapshots.iter().map(|sn| sn.int_state.counts[0]).collect();
        let total_flow: i64 = traj.substeps.iter().map(|r| r.flows[0] as i64).sum();
        // The audit identity from gh#270: Σ flow_infection == S₀ − S_final.
        assert_eq!(
            total_flow,
            s[0] - s[s.len() - 1],
            "seed stratum: Σ flow_infection must equal S₀ − S_final (gh#270)"
        );
        // And the path must begin at the true initial S (the t_start row).
        assert_eq!(s[0], 1000, "first written S must be S₀ = initial_counts (t_start row)");
    }

    fn obs(times: &[f64]) -> Vec<Observation> {
        times.iter().map(|&t| Observation { time: t, value: 0.0 }).collect()
    }

    fn sorted_map(g: &SubstepGrid) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = g.obs_at_substep.iter().map(|(&k, &val)| (k, val)).collect();
        v.sort();
        v
    }

    #[test]
    fn snap_grid_is_the_legacy_uniform_grid() {
        let observations = obs(&[3.0, 7.0, 10.0]);
        let g = build_substep_grid(0.0, 1.0, &observations, StepPolicy::Snap).unwrap();
        let expect: Vec<(f64, f64)> = (0..10).map(|s| (s as f64, 1.0)).collect();
        assert_eq!(g.steps, expect);
        assert_eq!(g.obs_at_substep, build_obs_at_substep(&observations, 0.0, 1.0).unwrap());
        assert_eq!(sorted_map(&g), vec![(2, 0), (6, 1), (9, 2)]);
    }

    #[test]
    fn exact_tiles_off_grid_obs_with_remainder() {
        let observations = obs(&[3.5, 7.0, 10.5]);
        let g = build_substep_grid(0.0, 1.0, &observations, StepPolicy::Exact).unwrap();
        assert_eq!(g.steps.len(), 12);
        let dts: Vec<f64> = g.steps.iter().map(|&(_, d)| d).collect();
        assert_eq!(dts, vec![1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.5]);
        // Each window's recorded substep ends exactly on its obs time.
        for (s, obs_t) in [(3usize, 3.5_f64), (7, 7.0), (11, 10.5)] {
            let (t0, d) = g.steps[s];
            assert!((t0 + d - obs_t).abs() < 1e-9, "substep {s} must land on obs {obs_t}");
        }
        assert_eq!(sorted_map(&g), vec![(3, 0), (7, 1), (11, 2)]);
        // 7.0 is on the GLOBAL grid but off the SHIFTED (anchored at 3.5) grid —
        // a window is tiled relative to its own start, so it lands via a remainder.
        assert!(g.steps.iter().any(|&(_, d)| d != 1.0), "off-grid windows must produce shortened substeps");
    }

    #[test]
    fn exact_on_grid_equals_snap_dt_one() {
        // On-grid obs at dt=1.0: Exact and Snap grids are identical.
        let observations = obs(&[3.0, 7.0, 10.0]);
        let snap = build_substep_grid(0.0, 1.0, &observations, StepPolicy::Snap).unwrap();
        let exact = build_substep_grid(0.0, 1.0, &observations, StepPolicy::Exact).unwrap();
        assert_eq!(exact, snap);
    }

    #[test]
    fn exact_on_grid_matches_snap_to_ulp_and_lands_exactly_fractional_dt() {
        // At dt=0.1 the grid SPACING differs from dt in FP, so EXACT (which clips
        // the window's final step via Schedule::substep) and SNAP (literal dt)
        // diverge by ≤1 ULP at each window's last step — the sanctioned
        // EXACT-stepper drift (substep-time proposal). The obs MAP is identical,
        // and EXACT lands exactly on each obs (the property SNAP lacks).
        let observations = obs(&[3.0, 5.0]);
        let snap = build_substep_grid(0.0, 0.1, &observations, StepPolicy::Snap).unwrap();
        let exact = build_substep_grid(0.0, 0.1, &observations, StepPolicy::Exact).unwrap();
        assert_eq!(exact.obs_at_substep, snap.obs_at_substep, "obs map must be identical");
        assert_eq!(exact.steps.len(), snap.steps.len());
        for (i, (&(et, ed), &(st, sd))) in exact.steps.iter().zip(&snap.steps).enumerate() {
            assert!((et - st).abs() <= 1e-12, "t0 differs by > 1 ULP at substep {i}: {et} vs {st}");
            assert!((ed - sd).abs() <= 1e-12, "dt_substep differs by > 1 ULP at substep {i}: {ed} vs {sd}");
        }
        // EXACT lands exactly on each obs (within FP), where SNAP rounds.
        for &idx in exact.obs_at_substep.keys() {
            let (t0, d) = exact.steps[idx];
            let obs_t = if t0 < 4.0 { 3.0 } else { 5.0 };
            assert!((t0 + d - obs_t).abs() < 1e-9, "exact substep {idx} must land on its obs");
        }
    }

    #[test]
    fn exact_t0_is_drift_free_within_window() {
        // Within a single obs window the t0 is the drift-free Schedule::substep_time
        // value (window_start + s·dt), never an accumulation. The window's final
        // step is the clipped remainder that lands on the obs.
        let observations = obs(&[5.0]);
        let g = build_substep_grid(0.0, 0.1, &observations, StepPolicy::Exact).unwrap();
        let n = g.steps.len();
        for (s, &(t0, d)) in g.steps.iter().enumerate() {
            assert_eq!(t0.to_bits(), (s as f64 * 0.1).to_bits(), "t0 not drift-free at {s}");
            if s + 1 < n {
                assert_eq!(d, 0.1, "interior substep must be a full dt");
            } else {
                // final step: clipped remainder landing on the obs
                assert!(d > 0.0 && d <= 0.1 + 1e-12);
                assert!((t0 + d - 5.0).abs() < 1e-9, "final step must land on the obs");
            }
        }
    }

    #[test]
    fn exact_window_substeps_sum_to_window_length() {
        // Σ dt_substep within each obs window equals the window length, and each
        // t0 is monotone — the relaxed invariant the consumers assert under exact.
        let observations = obs(&[2.5, 6.0, 9.3]);
        let g = build_substep_grid(0.0, 1.0, &observations, StepPolicy::Exact).unwrap();
        let mut prev_end = 0.0;
        for &(t0, d) in &g.steps {
            assert!(t0 >= prev_end - 1e-12, "t0 must be monotone (got {t0} after {prev_end})");
            assert!(d > 0.0 && d <= 1.0 + 1e-12, "0 < dt_substep ≤ dt, got {d}");
            prev_end = t0 + d;
        }
        // The last substep of the run lands on the last obs.
        let (lt, ld) = *g.steps.last().unwrap();
        assert!((lt + ld - 9.3).abs() < 1e-9);
    }

    #[test]
    fn empty_obs_yields_empty_grid() {
        let g = build_substep_grid(0.0, 1.0, &[], StepPolicy::Exact).unwrap();
        assert!(g.steps.is_empty() && g.obs_at_substep.is_empty());
    }

    // ── M2: sub-dt observation collision under Snap ──────────────────────
    //
    // Two DISTINCT, strictly-increasing obs closer than dt round to the same
    // substep index (interval_steps is round-to-nearest), collide on the same
    // `ObsAtSubstep` key, and the last-wins `map.insert` silently drops one
    // from the PGAS likelihood → biased posterior. The increasing-times guard
    // (`validate_obs_times_increasing`) is dt-independent and does NOT catch
    // this. The fix makes grid construction collision-detecting.

    #[test]
    fn snap_sub_dt_colliding_obs_is_rejected_by_build_obs_at_substep() {
        // t=3.0 and t=3.4 at dt=1, t_start=0 both round to substep index 2.
        let observations = obs(&[3.0, 3.4]);
        let result = build_obs_at_substep(&observations, 0.0, 1.0);
        assert!(
            result.is_err(),
            "two distinct obs within dt must be rejected, not silently collapsed"
        );
    }

    #[test]
    fn snap_sub_dt_colliding_obs_is_rejected_by_build_substep_grid() {
        let observations = obs(&[3.0, 3.4]);
        let result = build_substep_grid(0.0, 1.0, &observations, StepPolicy::Snap);
        assert!(
            result.is_err(),
            "Snap grid must reject sub-dt-colliding observation times"
        );
    }

    /// gh#1073: both collision messages name a remedy that exists (a dt that
    /// puts the times on the grid, or one finer than the smallest gap), never
    /// the `--obs-alignment` flag, which does not exist.
    #[test]
    fn collision_messages_name_a_remedy_that_exists() {
        for (times, what) in [(&[3.0, 3.4][..], "two times on one substep"),
                              (&[0.0, 0.3][..], "two times at the origin")] {
            let err = build_obs_at_substep(&obs(times), 0.0, 1.0)
                .expect_err(what).to_string();
            assert!(!err.contains("obs-alignment") && !err.contains("obs_alignment"),
                "{what}: names a setting that does not exist: {err}");
            assert!(err.contains("whole number of steps") && err.contains("finer than the smallest gap"),
                "{what}: must name the dt remedies: {err}");
        }
    }

    #[test]
    fn snap_non_colliding_obs_builds_grid_with_both_present() {
        // t=3.0 and t=6.0 at dt=1 land on distinct substeps (2 and 5).
        let observations = obs(&[3.0, 6.0]);
        let g = build_substep_grid(0.0, 1.0, &observations, StepPolicy::Snap)
            .expect("non-colliding obs must build fine");
        assert_eq!(sorted_map(&g), vec![(2, 0), (5, 1)]);
        let map = build_obs_at_substep(&observations, 0.0, 1.0)
            .expect("non-colliding obs must build fine");
        assert_eq!(map.len(), 2, "both observations must be present");
    }
}

#[cfg(test)]
mod theta_proposal_score_tests {
    //! gh#82. The θ-proposal boundary: which failures reject a proposal and
    //! which ones tear the chain down.
    //!
    //! These sit here rather than in the integration test because a *structural*
    //! error is unreachable from a built model's rate evaluation — every
    //! name-resolution failure surfaces at `CompiledModel::new`
    //! (`resolved_expr::resolve_expr`: "All name-not-found errors surface here
    //! at model construction time"), so no `.camdl` fixture can drive the
    //! propagate branch through `run_pgas`. Synthesizing the `SimError` is the
    //! only way to exercise it, and leaving it unexercised is how a
    //! "reject everything" regression would land unnoticed.
    use super::*;
    use crate::error::{CollapseKind, NegativeCountCause};

    fn components(total: f64) -> LogLikComponents {
        LogLikComponents {
            total, transition: total, observation: 0.0,
            observation_per_stream: Vec::new(), initial_state: 0.0,
        }
    }

    #[test]
    fn a_successful_evaluation_passes_its_total_through() {
        let score = theta_proposal_score(Ok(components(-12.5))).expect("Ok must not error");
        assert_eq!(score, -12.5);
        // Including the ordinary "this θ is ruled out" outcome, which
        // `complete_data_loglik` already reports as Ok(−∞).
        let score = theta_proposal_score(Ok(components(f64::NEG_INFINITY))).unwrap();
        assert_eq!(score, f64::NEG_INFINITY);
    }

    /// The gh#82 fix: every θ-dependent failure becomes a rejected proposal.
    /// `NonFiniteParameter` is the variant the issue names; `NegativePropensity`
    /// is the one that distinguishes `is_structural()` from the narrower
    /// `is_per_particle_recoverable()` and must reject too, so PGAS and PMMH
    /// agree about the same θ.
    #[test]
    fn theta_dependent_failures_are_rejected_as_neg_infinity() {
        let rejected: Vec<SimError> = vec![
            SimError::NonFiniteParameter { name: "tau".into(), value: f64::NEG_INFINITY, t: -101.0 },
            SimError::NumericalCollapse { kind: CollapseKind::DivByZero, t: 3.0 },
            SimError::NumericalCollapse { kind: CollapseKind::SqrtNegative, t: 3.0 },
            SimError::TableLookup("table 'k': index 5 out of bounds [0, 2)".into()),
            SimError::NegativePropensity { transition: "foi".into(), value: -0.5, t: 2.0 },
        ];
        for err in rejected {
            let shown = err.to_string();
            let score = theta_proposal_score(Err(err))
                .unwrap_or_else(|e| panic!("{shown} must reject the proposal, not propagate: {e}"));
            assert_eq!(
                score, f64::NEG_INFINITY,
                "a rejected proposal scores −∞ so log α is non-finite: {shown}",
            );
        }
    }

    /// Negative control. A structural failure fires for EVERY θ — rejecting it
    /// would leave the chain sampling a meaningless posterior and exiting 0.
    /// It must still propagate, verbatim.
    #[test]
    fn structural_failures_still_tear_the_chain_down() {
        let structural: Vec<SimError> = vec![
            SimError::Validation("model cannot run".into()),
            SimError::UnknownParameter("ghost".into()),
            SimError::UnknownCompartment("ghost".into()),
            SimError::ConfigMismatch { expected: "chain_binomial", got: "ode" },
            SimError::NegativeCount {
                compartment: "S".into(), attempted_value: -2, t: 4.0,
                cause: NegativeCountCause::InterventionAddNegative,
            },
        ];
        for err in structural {
            let shown = err.to_string();
            assert!(err.is_structural(), "control must exercise the structural branch: {shown}");
            let out = theta_proposal_score(Err(err));
            assert!(
                out.is_err(),
                "a structural error must propagate out of run_pgas, got Ok({:?}) for {shown}",
                out.ok(),
            );
        }
    }
}

#[cfg(test)]
mod prior_grad_tests {
    //! Finite-difference check of the per-parameter NUTS *target* gradient
    //! assembled exactly as `run_pgas`'s `log_prob_and_grad` closure does it:
    //!   value(z)    = prior.log_density(&param.prior_point(z)) + param.log_jacobian(z)
    //!   gradient(z) = prior_grad_z + param.jacobian_grad(z)
    //! where `(_, prior_grad_z) = prior.log_density_and_grad_z(...)`.
    //!
    //! The only existing FD gradient test (`tests/gradient_check.rs`) uses
    //! `Prior::Flat`, so the prior-gradient arms here had no coverage — this
    //! is the gate for them.
    use super::*;
    use crate::inference::prior::Density;
    use crate::inference::types::Transform;

    fn log_param(lo: f64, hi: f64) -> EstimatedParam {
        EstimatedParam {
            name: "p".into(), index: 0, initial: 1.0,
            transform: Transform::for_domain(lo, hi, true).expect("domain"),
        }
    }

    fn identity_param() -> EstimatedParam {
        EstimatedParam {
            name: "p".into(), index: 0, initial: 0.0,
            transform: Transform::Identity,
        }
    }

    /// Assemble the per-parameter z-scale target value the NUTS closure sees.
    fn target_value(prior: &Prior, param: &EstimatedParam, z: f64) -> f64 {
        prior.log_density(&param.prior_point(z)) + param.log_jacobian(z)
    }

    /// Assemble the analytic z-scale gradient the NUTS closure uses.
    fn target_grad(prior: &Prior, param: &EstimatedParam, z: f64) -> f64 {
        let (_, prior_grad_z) =
            prior.log_density_and_grad_z(&param.prior_point(z), param.transform_deriv(z));
        prior_grad_z + param.jacobian_grad(z)
    }

    fn assert_grad_matches_fd(prior: &Prior, param: &EstimatedParam, zs: &[f64]) {
        let eps = 1e-6;
        for &z in zs {
            let fd = (target_value(prior, param, z + eps)
                - target_value(prior, param, z - eps)) / (2.0 * eps);
            let an = target_grad(prior, param, z);
            let rel = if fd.abs() > 1e-6 { (an - fd).abs() / fd.abs() } else { (an - fd).abs() };
            assert!(rel < 1e-4,
                "{:?} @ z={}: analytic grad {} != fd {} (rel {:.2e})",
                prior, z, an, fd, rel);
        }
    }

    /// The value-vs-gradient check of every log-family prior on the two
    /// bounded maps a fit reaches, `Interval` and `LogInterval`: each reads
    /// ln θ (and beta ln(1 − θ)) and its z-derivative from the transform's
    /// `prior_point`, so a wrong sign or a missing term in either the prior's
    /// gradient arm or the point's derivatives shows as a disagreement with a
    /// finite difference of the value.
    #[test]
    fn log_family_priors_grad_matches_fd_on_the_bounded_maps() {
        let on = |transform: Transform| EstimatedParam {
            name: "p".into(), index: 0, initial: 0.5, transform,
        };
        let zs = [-4.0, -1.5, 0.0, 0.7, 3.0];
        let unit = [Transform::Interval { lo: 0.1, hi: 0.9 }, Transform::Interval { lo: 0.0, hi: 1.0 },
                    Transform::LogInterval { lo: 0.1, hi: 0.9 }];
        let positive = [Transform::Interval { lo: 0.0, hi: 2.0 }, Transform::Interval { lo: 0.05, hi: 5.0 },
                        Transform::LogInterval { lo: 0.01, hi: 5.0 }];
        for t in unit {
            assert_grad_matches_fd(&Prior::Fixed(Density::Beta { alpha: 2.0, beta: 5.0 }), &on(t), &zs);
            assert_grad_matches_fd(&Prior::Fixed(Density::Beta { alpha: 0.7, beta: 3.0 }), &on(t), &zs);
        }
        for t in unit.into_iter().chain(positive) {
            assert_grad_matches_fd(&Prior::Fixed(Density::Gamma { shape: 2.5, rate: 1.5 }), &on(t), &zs);
            assert_grad_matches_fd(&Prior::Fixed(Density::TransformedNormal { mean: -0.5, sd: 0.8 }), &on(t), &zs);
            assert_grad_matches_fd(&Prior::Fixed(Density::HalfNormal { sigma: 1.0 }), &on(t), &zs);
            assert_grad_matches_fd(&Prior::Fixed(Density::LogUniform { lower: 1e-3, upper: 10.0 }), &on(t), &zs);
        }
    }

    #[test]
    fn log_normal_grad_matches_fd() {
        // Regression: the TransformedNormal arm returned -(z-μ)/σ² but the
        // caller adds jacobian_grad = +1 unconditionally and log_density
        // pre-subtracts the -z Jacobian — leaving the gradient off by +1.
        let p = log_param(1e-4, 1e2);
        assert_grad_matches_fd(&Prior::Fixed(Density::TransformedNormal { mean: 1.0, sd: 0.5 }),
            &p, &[-1.0, 0.0, 0.7, 1.5]);
    }

    #[test]
    fn natural_scale_priors_grad_matches_fd() {
        // These arms already follow the natural-density convention; lock them.
        let lp = log_param(1e-4, 1e2);
        assert_grad_matches_fd(&Prior::Fixed(Density::HalfNormal { sigma: 1.0 }), &lp, &[-1.0, 0.0, 1.0]);
        assert_grad_matches_fd(&Prior::Fixed(Density::Gamma { shape: 2.0, rate: 1.5 }), &lp, &[-1.0, 0.0, 1.0]);
        assert_grad_matches_fd(&Prior::Fixed(Density::Exponential { rate: 0.7 }), &lp, &[-1.0, 0.0, 1.0]);
        let ip = identity_param();
        assert_grad_matches_fd(&Prior::Fixed(Density::Normal { mean: 0.3, sd: 0.8 }), &ip, &[-1.0, 0.0, 1.0]);
    }

    #[test]
    fn log_uniform_grad_matches_fd() {
        // On the log-interval map of its own box, log_uniform is uniform in
        // ln θ = ln lo + L·σ(z), so z has the logistic density σ(z)σ(−z) and
        // the target gradient is −tanh(z/2).
        let p = log_param(1e-5, 1e-2);
        assert!(matches!(p.transform, Transform::LogInterval { .. }));
        let zs = [-2.0, 0.0, 1.5];
        let prior = Prior::Fixed(Density::LogUniform { lower: 1e-5, upper: 1e-2 });
        assert_grad_matches_fd(&prior, &p, &zs);
        for &z in &zs {
            let g = target_grad(&prior, &p, z);
            assert!((g + (z / 2.0_f64).tanh()).abs() < 1e-9, "z={z}: gradient {g}");
        }
    }

    #[test]
    fn truncated_normal_grad_matches_fd() {
        // Identity transform, bounds = truncation support.
        let ip = identity_param();
        assert_grad_matches_fd(
            &Prior::Fixed(Density::TruncatedNormal { mean: 0.7, sd: 0.2, lower: 0.3, upper: 1.0 }),
            &ip, &[0.4, 0.7, 0.95]);
        // Logit transform onto [0.3, 1.0] — bounds equal truncation support.
        let lp = EstimatedParam {
            name: "p".into(), index: 0, initial: 0.7,
            transform: Transform::Interval { lo: 0.3, hi: 1.0 },
        };
        assert_grad_matches_fd(
            &Prior::Fixed(Density::TruncatedNormal { mean: 0.7, sd: 0.2, lower: 0.3, upper: 1.0 }),
            &lp, &[-1.0, 0.0, 1.0]);
    }
}
