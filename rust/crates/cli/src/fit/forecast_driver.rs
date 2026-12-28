//! The fixed-origin forecast driver (`docs/engineering/forecasting.md` §3.5;
//! D39, D53, D54, D57).
//!
//! For each posterior draw it runs the existing bootstrap particle filter over
//! the plan's conditioning rows plus its targets, each appended to its stream as a
//! declared period with no value the filter assimilates, and reads each
//! stream's predictive draws from the observation model at each target's end.
//! A target with a held-out value carries it as a held-out cell (D79), which
//! only the filter's scoring likelihood reads. Rows ending after the origin
//! are never handed to the filter as observations, so nothing after the origin
//! is assimilated. A stop after the origin holds no observed value, so the filter
//! does not assimilate there and skips the resampling call altogether (D72):
//! no particle is copied into another's slot after the origin, which is what
//! makes particle `i`'s draws across targets one joint sample.
//!
//! No draw is dropped (D53): a filter that fails, collapses, or loses a
//! particle after the origin fails the forecast with the draw, the time and
//! the cause.
//!
//! Each draw's state at the origin has one of two sources
//! ([`OriginInputs`]). Under the filter source the filter runs from the start
//! of the run through the conditioning rows. Under the fit source the filter
//! starts after the origin's stop from replicates of the restart state the
//! PGAS fit stored with the draw (`SwarmStart::At`), and propagates, fires
//! effects and reads targets after the origin exactly as the filter source
//! does.

use std::sync::Arc;

use sim::inference::multi_stream_obs::{MultiStreamObsModel, StreamSpec};
use sim::inference::obs_attempt::ObsCellState;
use sim::inference::traits::{ObservationModel, SMCConfig};
use sim::inference::particle_filter::{bootstrap_filter_capturing, bootstrap_filter_from, SwarmCheckpoint, SwarmStart};
use sim::inference::{BoundObs, ChainBinomialProcess, Period, PrequentialStops, ProcessModel, StreamTimes};

use super::forecast_plan::ForecastPlan;
use super::observed_rows::Measures;
use super::runner::ObsStream;
use sim::time::TIME_TIE_EPS;
use super::training_partition::{row_digest, RowPrefix};

/// The rows the latent state at the forecast origin is conditioned on
/// (`docs/engineering/forecasting.md` §1.3), whichever source computed it.
///
/// Its fields are private to this module, and its one constructor is
/// [`conditioning`], which builds it from the rows handed to the driver after
/// checking that they are the plan's conditioning rows and that none ends
/// after the origin.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StateConditioning {
    through: f64,
    valued_through: Option<f64>,
    rows: Vec<RowPrefix>,
}

impl StateConditioning {
    /// The end of the last conditioning row, in model time.
    pub(crate) fn through(&self) -> f64 {
        self.through
    }

    /// The conditioning rows of each stream: per stream, the number of its
    /// first rows and their digest.
    pub(crate) fn rows(&self) -> &[RowPrefix] {
        &self.rows
    }

    /// The end of the latest of those rows that holds a value, in model
    /// time; `None` when every one is `NA`. A trailing `NA` row ends the
    /// conditioning rows, [`Self::through`], and not this.
    pub(crate) fn conditioning_end(&self) -> Option<f64> {
        self.valued_through
    }
}

/// Pre-computed filter checkpoint at one origin, captured during a single
/// multi-origin rolling pass ([`run_rolling_checkpoints`]).
#[derive(Clone)]
pub(crate) struct OriginCheckpoint {
    /// Index of the origin's stop on the conditioning observation axis.
    pub stop: usize,
    /// Filtered swarm immediately after `stop` (post-resampling and flow reset),
    /// including exact RNG streams for bit-identical continuation.
    pub checkpoint: SwarmCheckpoint,
    /// Per-stop incremental log-likelihoods for stops `0..=stop`.
    pub ll_increments: Vec<f64>,
    /// Last assimilating stop at or before `stop`, for manifest diagnostics.
    pub last_assimilation: Option<LastAssimilation>,
    /// Interval slot names (`obs_model.incidence_streams()`) in the rolling
    /// filter's `acc` order, verified against each origin's observation model.
    pub slots: Vec<String>,
}

/// Where each draw's state at the origin comes from, with the parameter
/// vectors of the draws, one per draw, in the driver's order.
pub(crate) enum OriginInputs<'a> {
    /// Each draw's filter runs from `t_start` through the conditioning rows.
    Filter { param_sets: &'a [Vec<f64>] },
    /// Fixed parameter point (`PlugIn`): run ONE `P`-particle filter from
    /// `t_start` through the origin stop (capturing its `SwarmCheckpoint`) and
    /// fan out draws `1..n_draws` from that checkpoint with independent forward
    /// RNG streams, skipping all pre-origin filtering for draws `1..n_draws`.
    FilterSharedPoint { params: &'a [f64], n_draws: usize },
    /// Pre-computed checkpoints captured by [`run_rolling_checkpoints`].
    /// For `PlugIn`, `checkpoints.len() == 1` while `param_sets.len() >= 1`:
    /// draw 0 resumes directly from `checkpoints[0]` (bit-identical to a
    /// standalone `--origin` run) and draws `1..n_draws` fan out via
    /// `checkpoints[0].checkpoint.with_seed(...)`. For `Posterior`,
    /// `checkpoints.len() == param_sets.len()` and draw `d` resumes directly
    /// from `checkpoints[d]`.
    FilterCheckpoints {
        param_sets: &'a [Vec<f64>],
        checkpoints: &'a [OriginCheckpoint],
    },
    /// Each draw starts after the origin from replicates of the restart state
    /// the fit stored with it; `ensemble.draws()[d]` is draw `d`.
    Fit { param_sets: &'a [Vec<f64>], ensemble: &'a crate::fit::origin_ensemble::OriginEnsemble },
}

/// How the state at the origin was computed, with what each source reports.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum StateComputed {
    /// A filter per draw: its particle count and, per draw, its last
    /// assimilation (D85), `None` when no stop before the origin held an
    /// observed value.
    Filter { n_particles: usize, last_assimilation: Vec<Option<LastAssimilation>> },
    /// The fit's stored states: the ensemble's draw counts and digest, and
    /// the replicates simulated from each draw's state.
    Fit { counts: crate::fit::origin_ensemble::EnsembleCounts, digest: String, replicates: usize },
}

/// What the driver computed.
#[derive(Debug)]
pub(crate) struct Forecast {
    pub plan: ForecastPlan,
    pub state: StateConditioning,
    pub n_draws: usize,
    /// The forward trajectories per draw: the filter's particles under the
    /// filter source, the replicates of the draw's state under the fit source.
    pub n_particles: usize,
    /// The binomial sampler the filters drew with.
    pub binomial: sim::rng::BinomialAlgorithm,
    /// `draws[k][s]`: the predictive draw of the observation at target `k`
    /// (the plan's order), sample `s = draw · n_particles + particle`. One `s`
    /// across targets is one particle's trajectory (D54).
    pub draws: Vec<Vec<f64>>,
    /// Per target, in the plan's order: each sample's log-likelihood of the
    /// target's held-out value (D79), `ℓ[s] = log p(y_held_out | x_s, θ_m)`,
    /// in the layout of `draws`; `None` for a target with no held-out value.
    /// Evaluated by the filter's own likelihood at the target's end, before
    /// anything could be assimilated there (D56); it enters no weight, so no
    /// other field of the forecast depends on the held-out values.
    pub held_out_log_liks: Vec<Option<Vec<f64>>>,
    /// Per target, why a held-out row it names is not scored
    /// ([`HeldOutValues`]): never a reason the prediction was refused.
    #[cfg_attr(not(test), allow(dead_code))] // read by Stage 6's score artifact
    pub not_scored: Vec<Option<String>>,
    /// The same layout, holding each particle's expected observation
    /// `E[y | x, θ]` at the target, when the caller asked for it.
    #[cfg_attr(not(test), allow(dead_code))] // the command does not ask for it
    pub expected: Option<Vec<Vec<f64>>>,
    /// Per draw, what its filter did at the stops at or before the origin:
    /// the record two scenario arms must share (D50). Empty unless
    /// [`DriverConfig::trace_pre_origin`] asked for it.
    pub pre_origin: Vec<PreOriginTrace>,
    /// How each draw's state at the origin was computed.
    pub computed: StateComputed,
    /// Per draw, the particles' states and log-weights at the last stop at
    /// or before the origin, before resampling, when the caller asked for
    /// the expected observations (they come from the same ancestry record).
    #[cfg_attr(not(test), allow(dead_code))] // read by the scenario-arm test
    pub origin_states: Option<Vec<(Vec<Vec<f64>>, Vec<f64>)>>,
    /// What the draws' weights at the origin are computed from.
    pub ratios: OriginRatios,
}

/// A draw's filter at its last assimilation, the last stop at or before the
/// origin that held an observed value (D85): the effective sample size of
/// the particle weights there, before resampling, and its time. It
/// characterises the Monte Carlo reliability of the state the forecast
/// starts from; it says nothing of how many distinct ancestors the particles
/// have, and nothing of the forecast's accuracy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LastAssimilation {
    pub time: f64,
    pub ess: f64,
}

/// One draw's filter at the stops at or before the forecast origin: the
/// log-likelihood increment and the effective sample size at each, and a
/// SHA-256 over every particle's per-stream log-likelihood and predictive
/// draw there. Two arms whose models agree before the origin, run with the
/// same seed, have bit-identical traces; any difference means an arm changed
/// what was filtered.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PreOriginTrace {
    pub times: Vec<f64>,
    pub ll_increments: Vec<f64>,
    pub ess: Vec<f64>,
    pub particles: [u8; 32],
}

impl PreOriginTrace {
    /// Where `other` first departs from this trace: the time of the first
    /// stop whose log-likelihood increment or ESS differs bitwise, and which;
    /// or, when those agree everywhere, the particle record as a whole.
    pub(crate) fn first_difference(&self, other: &PreOriginTrace) -> Option<(Option<f64>, &'static str)> {
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
        if self.times.len() != other.times.len() {
            return Some((None, "the number of stops before the origin"));
        }
        for i in 0..self.times.len() {
            if !same(self.ll_increments[i], other.ll_increments[i]) {
                return Some((Some(self.times[i]), "the log-likelihood increment"));
            }
            if !same(self.ess[i], other.ess[i]) {
                return Some((Some(self.times[i]), "the effective sample size"));
            }
        }
        (self.particles != other.particles)
            .then_some((None, "the particles' log-likelihoods or predictive draws"))
    }
}

/// Why a forecast failed (D53).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ForecastFailure {
    /// The posterior draw (its index in the cloud handed to the driver), or
    /// `None` for a failure before any draw ran.
    pub draw: Option<usize>,
    /// The model time of the failure, when one is known.
    pub time: Option<f64>,
    pub cause: String,
    /// The option that changes the failure, when it is a loss of particles
    /// that more of them can prevent.
    pub remedy: Option<LostParticles>,
}

/// A draw's particles lost (`SimError::PFDegenerate`), and the option that
/// sets how many it had: `--particles` for a filter's swarm, `--replicates`
/// for the trajectories simulated from a fit's stored state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum LostParticles {
    Filter,
    FitStates,
}

impl ForecastFailure {
    /// The failure in a sentence, naming the draw as `name_draw` says: the
    /// driver knows only a draw's index among the parameter sets it was
    /// handed, and the caller knows which posterior draw that is.
    pub(crate) fn describe(&self, name_draw: impl Fn(usize) -> String) -> String {
        let mut s = String::from("the forecast failed");
        if let Some(d) = self.draw {
            s += &format!(" on {}", name_draw(d));
        }
        if let Some(t) = self.time {
            s += &format!(" at t = {t}");
        }
        s += &format!(": {}. No draw is dropped from a forecast, so none was written.", self.cause);
        match self.remedy {
            Some(LostParticles::Filter) => {
                s + " Rerun with more particles (--particles), or check the fit and the rows before the origin."
            }
            Some(LostParticles::FitStates) => {
                s + " Rerun with more replicates (--replicates), or check the fit and the rows before the origin."
            }
            None => s,
        }
    }
}

impl std::fmt::Display for ForecastFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.describe(|d| format!("parameter set {d} of those handed to the driver")))
    }
}

fn setup(cause: impl Into<String>) -> ForecastFailure {
    ForecastFailure { draw: None, time: None, cause: cause.into(), remedy: None }
}

/// The driver's settings.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DriverConfig {
    pub n_particles: usize,
    pub dt: f64,
    pub base_seed: u64,
    /// Also record each particle's expected observation at each target.
    /// Records the filter's ancestry, whose memory grows with particles ×
    /// compartments × steps; tests read it, the command does not.
    pub record_expected: bool,
    /// Record every stop and build each draw's [`PreOriginTrace`], which
    /// scenario arms are compared by. Only a forecast with more than one arm
    /// needs it; without it the filter keeps its record only where the
    /// forecast reads it (D84).
    pub trace_pre_origin: bool,
    /// The binomial sampler the propagation draws use (gh#747): the one the
    /// fit's method ran, so a forecast continues the process the fit
    /// filtered with the same draws.
    pub binomial: sim::rng::BinomialAlgorithm,
    /// The training extent T, the latest end among every stream's training
    /// rows: the stops after it, through the origin, are those whose
    /// likelihood increments weight the draws ([`OriginRatios`]).
    pub training_extent: f64,
    /// Whether the draws are reweighted by the rows after T
    /// (`--parameter-update reweight` on a posterior). A draw whose filter
    /// gives such a row zero likelihood then has weight zero, and its targets
    /// are read from a filter over its rows with every value from that row on
    /// withheld; otherwise the zero fails the forecast, as one on a training
    /// row always does.
    pub reweight: bool,
}

/// What the draws' weights at a forecast's origin are computed from: the
/// stops at or before the origin, whether each assimilates a row with a value
/// after the training extent, and each draw's filter over them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OriginRatios {
    pub stops: Vec<f64>,
    pub updates: Vec<bool>,
    /// Per draw, in the order of the parameter sets: its log-likelihood
    /// increment at each of `stops`, and the first of them at which it gave a
    /// row after the training extent zero likelihood.
    pub filters: Vec<crate::fit::draw_weights::DrawFilter>,
}

/// The seed of draw `d`, for every filter `camdl predict` runs per posterior
/// draw (the one-step band and the forecast): reproducible from the base seed
/// and the draw's index alone, and keyed on the index so a skipped draw does
/// not shift the seeds after it.
pub(crate) fn draw_seed(base_seed: u64, draw: usize) -> u64 {
    base_seed ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(draw as u64 + 1))
}

/// Each target's held-out value, in the plan's order (D79): the value of the
/// held-out row the target names, bound as an
/// [`ObsCell::HeldOut`](sim::inference::ObsCell::HeldOut), which the filter
/// never assimilates and only its scoring likelihood reads. A target is not
/// scored, and records why, when its row is `NA`, when the binder's checks
/// refuse its value against the target's design (a count above its trials),
/// or when the forecast is prospective and the stream reads a design: a
/// prospective forecast is not scored. None of this can refuse a prediction.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HeldOutValues {
    values: Vec<Option<f64>>,
    not_scored: Vec<Option<String>>,
}

impl HeldOutValues {
    /// No held-out value at any target: a forecast that is not scored.
    #[cfg(test)]
    pub(crate) fn none(plan: &ForecastPlan) -> Self {
        let n = plan.targets().len();
        HeldOutValues { values: vec![None; n], not_scored: vec![None; n] }
    }

    /// The values of the rows `plan`'s targets name, read from `held_out`
    /// (each stream's rows after its training prefix, by file), screened
    /// against each target's design by the binder's checks; `model` holds
    /// the streams' observation models.
    pub(crate) fn from_rows(
        plan: &ForecastPlan,
        held_out: &std::collections::BTreeMap<String, Vec<super::forecast_plan::HeldOut>>,
        model: &ir::Model,
    ) -> Result<Self, String> {
        let mut rows = Vec::with_capacity(plan.targets().len());
        for t in plan.targets() {
            let Some(at) = t.observed else {
                rows.push(None);
                continue;
            };
            let row = held_out.get(&t.stream).and_then(|rows| rows.iter()
                .find(|h| h.file == at.file && h.row.position == at.position))
                .ok_or_else(|| format!(
                    "internal error: target of '{}' ending at {} names its {}, which was not read",
                    t.stream, t.measures.end(), at.describe()))?;
            rows.push(Some((row.row.clone(), at.describe())));
        }
        Self::screened(plan, rows, model, Mismatch::NotScored)
    }

    /// The values of the outcome rows that measure each target's period or
    /// instant, read from `outcomes` (each leaf's rows after the ones the
    /// prediction conditioned on), screened as [`Self::from_rows`] screens
    /// them. Two rows measuring one target are refused.
    pub(crate) fn from_outcomes(
        plan: &ForecastPlan,
        outcomes: &crate::fit::scoring::OutcomeBinding,
        model: &ir::Model,
    ) -> Result<Self, String> {
        let mut rows = Vec::with_capacity(plan.targets().len());
        for t in plan.targets() {
            let matching: Vec<&super::observed_rows::ObservedRow> = outcomes
                .after_conditioning(&t.stream)
                .iter()
                .filter(|r| super::forecast_plan::same_span(&r.measures, &t.measures))
                .collect();
            match matching[..] {
                [] => rows.push(None),
                [r] => rows.push(Some((r.clone(), format!("outcome row {} of '{}'", r.position + 1, t.stream)))),
                [a, b, ..] => return Err(format!(
                    "the outcome rows {} and {} of '{}' both measure the target ending at {}; each \
                     target is scored against one row",
                    a.position + 1, b.position + 1, t.stream, t.measures.end())),
            }
        }
        Self::screened(plan, rows, model, Mismatch::Refused)
    }

    /// Each target's row, as `(row, how a message names it)`, screened. A
    /// design-reading target whose row was observed under other design values
    /// than the forecast read is, by `mismatch`, not scored or refuses the
    /// whole score; every target is checked before any is scored.
    fn screened(
        plan: &ForecastPlan,
        rows: Vec<Option<(super::observed_rows::ObservedRow, String)>>,
        model: &ir::Model,
        mismatch: Mismatch,
    ) -> Result<Self, String> {
        use sim::inference::ObsCell;
        let mut values = Vec::with_capacity(plan.targets().len());
        let mut not_scored = Vec::with_capacity(plan.targets().len());
        let mut mismatched: Vec<String> = Vec::new();
        for (t, row) in plan.targets().iter().zip(rows) {
            let Some((row, named)) = row else {
                values.push(None);
                not_scored.push(None);
                continue;
            };
            let obs = model.observations.iter().find(|o| o.name == t.stream)
                .ok_or_else(|| format!("internal error: no observation block '{}'", t.stream))?;
            let reads_design = !sim::inference::multi_stream_obs::aux_refs_in_likelihood(&obs.likelihood).is_empty();
            let screened: Result<f64, String> = match row.cell {
                None => Err(format!("its {named} is NA")),
                Some(ObsCell::HeldOut(_)) => return Err(format!(
                    "internal error: the {named} of '{}' was read as a held-out cell; a row read \
                     from a file holds an observed value or NA", t.stream)),
                Some(ObsCell::Scalar(v)) => {
                    // A forecast is scored only against an outcome observed
                    // under the design values it read, whatever their
                    // provenance: under other values it is a forecast of
                    // another quantity.
                    let provenance = plan.design().get(&t.stream).copied();
                    match reads_design.then(|| design_mismatch(t, &row, &obs.source, provenance)).flatten() {
                        Some(why) if mismatch == Mismatch::Refused => {
                            mismatched.push(why);
                            Ok(v)
                        }
                        Some(why) => Err(why),
                        None => match sim::inference::multi_stream_obs::held_out_value_refusal(
                            obs, t.measures.end(), v, &t.design)
                        {
                            None => Ok(v),
                            Some(why) => Err(format!("its {named} cannot be scored: {why}")),
                        },
                    }
                }
            };
            match screened {
                Ok(v) => { values.push(Some(v)); not_scored.push(None); }
                Err(why) => { values.push(None); not_scored.push(Some(why)); }
            }
        }
        if !mismatched.is_empty() {
            return Err(format!(
                "the score is refused, and nothing is written: {}",
                mismatched.join("\n  ")
            ));
        }
        Ok(HeldOutValues { values, not_scored })
    }

    /// The value bound at target `k`, when it is scored.
    pub(crate) fn at(&self, k: usize) -> Option<f64> {
        self.values[k]
    }

    /// Why target `k`'s row is not scored, when it names one that is not.
    pub(crate) fn not_scored(&self, k: usize) -> Option<&str> {
        self.not_scored[k].as_deref()
    }

    fn len(&self) -> usize {
        self.values.len()
    }
}

/// Run the forecast `plan` describes. `training` is every bound stream, each
/// cut to the rows it conditions on, which must be the plan's conditioning
/// rows, by row count and digest; `held_out` holds each target's held-out
/// value ([`HeldOutValues::none`] for a forecast that is not scored);
/// `compiled` is
/// the fitted model with its run extent reaching the plan's latest target end
/// (D49); `origin` holds one parameter vector per posterior draw and where
/// each draw's state at the origin comes from.
pub(crate) fn fixed_origin_forecast(
    plan: ForecastPlan,
    training: &[ObsStream],
    held_out: &HeldOutValues,
    compiled: Arc<sim::CompiledModel>,
    origin_inputs: OriginInputs<'_>,
    config: DriverConfig,
) -> Result<Forecast, ForecastFailure> {
    let origin = plan.origin();
    if held_out.len() != plan.targets().len() {
        return Err(setup(format!(
            "internal error: {} held-out values for {} targets", held_out.len(), plan.targets().len())));
    }
    let (n_draws, shared_point_params, precomputed_cps, ensemble) = match origin_inputs {
        OriginInputs::Filter { param_sets } => (param_sets.len(), None, None, None),
        OriginInputs::FilterSharedPoint { params, n_draws } => (n_draws, Some(params), None, None),
        OriginInputs::FilterCheckpoints { param_sets, checkpoints } => {
            (param_sets.len(), None, Some((param_sets, checkpoints)), None)
        }
        OriginInputs::Fit { param_sets, ensemble } => (param_sets.len(), None, None, Some((param_sets, ensemble))),
    };
    let param_at = |d: usize| -> &[f64] {
        match origin_inputs {
            OriginInputs::Filter { param_sets } => &param_sets[d],
            OriginInputs::FilterSharedPoint { params, .. } => params,
            OriginInputs::FilterCheckpoints { param_sets, .. } => &param_sets[d],
            OriginInputs::Fit { param_sets, .. } => &param_sets[d],
        }
    };
    if let Some((ps, e)) = ensemble {
        if e.draws().len() != ps.len() {
            return Err(setup(format!(
                "internal error: {} stored states for {} parameter sets", e.draws().len(), ps.len())));
        }
        if config.trace_pre_origin || config.record_expected {
            return Err(setup(
                "internal error: a forecast from the fit's states compares no arms and records no ancestry"));
        }
    }
    if let Some((ps, cps)) = precomputed_cps {
        if cps.len() != 1 && cps.len() != ps.len() {
            return Err(setup(format!(
                "internal error: {} rolling checkpoints for {} parameter sets", cps.len(), ps.len())));
        }
        if config.trace_pre_origin || config.record_expected {
            return Err(setup(
                "internal error: a checkpointed rolling forecast compares no arms and records no ancestry"));
        }
    }
    let expected = plan.conditioning().prefixes().map_err(setup)?;
    let state = conditioning(&plan, training, &expected)?;
    let specs = specs_with_targets(&plan, training, held_out)?;
    let names: Vec<String> = training.iter().map(|s| s.name.clone()).collect();
    let t_start = compiled.model.simulation.t_start;
    let (bound, _report) = BoundObs::bind(t_start, specs)
        .map_err(|r| setup(format!("the training rows and targets do not bind:\n{}", r.render())))?;
    let obs_model = MultiStreamObsModel::new(bound, compiled.clone())
        .map_err(|e| setup(format!("observation model construction failed: {e:?}")))?;

    // Each target's (stream, union index): read by the stream's own schedule,
    // never by a sibling's value at the same time.
    let n_union = obs_model.n_observations();
    let union_times: Vec<f64> = (0..n_union).map(|i| obs_model.obs_time(i)).collect();
    let at: Vec<(usize, usize)> = plan.targets().iter()
        .map(|t| declared_read(&obs_model, &names, &t.stream, t.measures.end()))
        .collect::<Result<_, _>>()?;
    let after_origin: Vec<usize> = (0..n_union).filter(|&i| union_times[i] > origin + TIME_TIE_EPS).collect();
    // Under the fit source: the stop the stored states are at, and the
    // interval slots the replicated swarm fills.
    let origin_stop = match ensemble {
        None => None,
        Some(_) => Some((0..n_union).rev().find(|&i| (union_times[i] - origin).abs() <= TIME_TIE_EPS)
            .ok_or_else(|| setup(format!("internal error: no stop of the observation axis at the origin t = {origin}")))?),
    };
    let slots: Vec<String> = obs_model.incidence_streams().into_iter().map(|(n, _)| n).collect();

    crate::fit::methods::check_model_capabilities(
        crate::run_meta::InferenceBackend::ChainBinomial, &compiled).map_err(setup)?;
    let process = ChainBinomialProcess::new(compiled.clone());
    let smc = SMCConfig {
        n_particles: config.n_particles,
        dt: config.dt,
        t_start,
        skip_first_obs_from_loglik: false,
        record_ancestry: config.record_expected, path_recording: Default::default(),
        record_prequential: true,
        record_predictions: false,
        record_stream_means: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: config.binomial,
    };

    // D84: keep the prequential record only where it is read below: the
    // stops after the origin (the death check) and the targets, and, when
    // scenario arms are to be compared, every stop at or before the origin
    // too, which feeds each draw's [`PreOriginTrace`].
    let after_record_at = PrequentialStops::only(after_origin.iter().copied().chain(at.iter().map(|&(_, ui)| ui)));
    let record_at = match config.trace_pre_origin {
        true => PrequentialStops::every(),
        false => after_record_at.clone(),
    };

    let n = config.n_particles;
    let mut draws: Vec<Vec<f64>> = vec![Vec::with_capacity(n_draws * n); at.len()];
    let mut held_out_log_liks: Vec<Option<Vec<f64>>> = (0..at.len())
        .map(|k| held_out.at(k).map(|_| Vec::with_capacity(n_draws * n)))
        .collect();
    let mut expected: Option<Vec<Vec<f64>>> =
        config.record_expected.then(|| vec![Vec::with_capacity(n_draws * n); at.len()]);
    let before_origin: Vec<usize> = (0..n_union).filter(|i| !after_origin.contains(i)).collect();
    let shared_origin_stop: Option<usize> = before_origin.last().copied();
    let mut pre_origin: Vec<PreOriginTrace> = Vec::with_capacity(n_draws);
    let mut last_assimilation: Vec<Option<LastAssimilation>> = Vec::with_capacity(n_draws);
    let mut origin_states: Option<Vec<(Vec<Vec<f64>>, Vec<f64>)>> =
        config.record_expected.then(|| Vec::with_capacity(n_draws));
    // The stops at or before the origin are a prefix of the axis; a stop
    // there updates the weights when it assimilates a row ending after T.
    let after_training = |i: usize| union_times[i] > config.training_extent + TIME_TIE_EPS;
    let n_before = before_origin.len();
    let updates: Vec<bool> = (0..n_before).map(|i| after_training(i) && obs_model.assimilates_at(i)).collect();
    // The observation model with every value from `from` on withheld: a
    // filter over it computes what the filter over `obs_model` computes up
    // to its first stop at `from`, where it assimilates nothing.
    let withholding_from = |from: f64| -> Result<MultiStreamObsModel, ForecastFailure> {
        let streams: Vec<ObsStream> = training.iter().map(|s| s.withholding_from(from)).collect();
        let (bound, _report) = BoundObs::bind(t_start, specs_with_targets(&plan, &streams, held_out)?)
            .map_err(|r| setup(format!("the training rows and targets do not bind:\n{}", r.render())))?;
        MultiStreamObsModel::new(bound, compiled.clone())
            .map_err(|e| setup(format!("observation model construction failed: {e:?}")))
    };
    let mut filters: Vec<crate::fit::draw_weights::DrawFilter> = Vec::with_capacity(n_draws);
    // For FilterSharedPoint with n_draws > 1, draw 0 captures the swarm at
    // `shared_origin_stop` so draws 1..n_draws fan out from it without
    // re-running the pre-origin filter.
    let mut shared_cp: Option<(usize, SwarmCheckpoint)> = None;
    let use_shared_fanout = shared_point_params.is_some()
        && n_draws > 1
        && shared_origin_stop.is_some()
        && !config.record_expected;
    for d in 0..n_draws {
        let params = param_at(d);
        let fail = |time: Option<f64>, cause: String| ForecastFailure { draw: Some(d), time, cause, remedy: None };
        let stopped = |e: sim::SimError| {
            let (time, remedy) = match &e {
                sim::SimError::PFDegenerate { obs_window, .. } => (
                    union_times.get(*obs_window).copied(),
                    Some(if ensemble.is_some() { LostParticles::FitStates } else { LostParticles::Filter }),
                ),
                _ => (None, None),
            };
            ForecastFailure { remedy, ..fail(time, format!("the particle filter stopped: {e}")) }
        };
        // Fast path A: pre-computed rolling checkpoints (`--origins`).
        if let Some((_, cps)) = precomputed_cps {
            let cp = if cps.len() == 1 { &cps[0] } else { &cps[d] };
            let stop = shared_origin_stop.ok_or_else(|| fail(
                Some(origin),
                format!("internal error: no stop of the observation axis at the origin t = {origin}"),
            ))?;
            if cp.stop != stop || (cp.checkpoint.t() - union_times[stop]).abs() > TIME_TIE_EPS || cp.slots != slots {
                return Err(fail(
                    Some(origin),
                    format!(
                        "internal error: rolling checkpoint at stop {} (t = {}) does not match origin stop {} (t = {})",
                        cp.stop, cp.checkpoint.t(), stop, union_times[stop]
                    ),
                ));
            }
            let mut active_cp = if cps.len() == 1 && d > 0 {
                cp.checkpoint.with_seed(draw_seed(config.base_seed, d), config.binomial)
            } else {
                cp.checkpoint.clone()
            };
            // Target periods appended after `origin` may open at `stop` where
            // the conditioning-only rolling model had no opening period; apply
            // `obs_model`'s due resets at `stop` so newly-opened target bins
            // start at zero while spanning bins keep their accumulation.
            active_cp.apply_resets_at(&obs_model, stop);
            let (result, _) = bootstrap_filter_from(
                &process, &obs_model, params, &smc, draw_seed(config.base_seed, d),
                &after_record_at, SwarmStart::At { stop, checkpoint: &active_cp }, None,
            ).map_err(stopped)?;
            if let Some(c) = &result.collapse {
                return Err(fail(union_times.get(c.obs_index).copied(), format!("the filter collapsed: {c}")));
            }
            filters.push(crate::fit::draw_weights::DrawFilter::new(cp.ll_increments.clone(), None));
            let preq = result.prequential
                .ok_or_else(|| fail(None, "internal error: no prequential record".into()))?;
            for &i in &after_origin {
                if preq.log_liks[i].len() != n {
                    return Err(fail(Some(union_times[i]), format!(
                        "internal error: the death check has {} of {n} particles' weights at this stop",
                        preq.log_liks[i].len())));
                }
                if let Some(p) = preq.log_liks[i].iter().position(|w| !w.is_finite()) {
                    return Err(fail(Some(union_times[i]), format!(
                        "particle {p} died after the forecast origin t = {origin} (a numerical \
                         failure of the step, such as a negative count, not epidemic extinction)")));
                }
            }
            for (k, &(si, ui)) in at.iter().enumerate() {
                let ys = &preq.per_stream_samples[ui][si];
                if let Some(p) = ys.iter().position(|y| !y.is_finite()) {
                    let hint = if obs_model.stream_uses_flow_projection(si) {
                        " (for example, an unregularized 0 / 0 flow ratio against n > 0 trials; \
                         regularize with stream-local flow bindings)"
                    } else {
                        ""
                    };
                    return Err(fail(Some(union_times[ui]), format!(
                        "particle {p}'s draw for stream '{}' is not finite ({}) — the observation \
                         kernel is undefined here{hint}",
                        names[si], ys[p])));
                }
                draws[k].extend_from_slice(ys);
                if let Some(ll) = held_out_log_liks[k].as_mut() {
                    let lls = preq.per_stream_held_out_log_liks.get(ui).and_then(|v| v.get(si))
                        .filter(|v| v.len() == n)
                        .ok_or_else(|| fail(Some(union_times[ui]), format!(
                            "internal error: the filter kept no held-out log-likelihood for stream '{}' \
                             at this target", names[si])))?;
                    if let Some(p) = lls.iter().position(|l| l.is_nan()) {
                        return Err(fail(Some(union_times[ui]), format!(
                            "particle {p}'s log-likelihood of the held-out value of stream '{}' is NaN",
                            names[si])));
                    }
                    ll.extend_from_slice(lls);
                }
            }
            last_assimilation.push(cp.last_assimilation);
            continue;
        }
        // Fast path B: FilterSharedPoint fan-out for draws `1..n_draws` using
        // draw 0's captured checkpoint at `shared_origin_stop`.
        if let Some((stop, ref cp)) = shared_cp {
            let reseeded = cp.with_seed(draw_seed(config.base_seed, d), config.binomial);
            let (result, _) = bootstrap_filter_from(
                &process, &obs_model, params, &smc, draw_seed(config.base_seed, d),
                &after_record_at, SwarmStart::At { stop, checkpoint: &reseeded }, None,
            ).map_err(stopped)?;
            if let Some(c) = &result.collapse {
                return Err(fail(union_times.get(c.obs_index).copied(), format!("the filter collapsed: {c}")));
            }
            filters.push(filters[0].clone());
            let preq = result.prequential
                .ok_or_else(|| fail(None, "internal error: no prequential record".into()))?;
            for &i in &after_origin {
                if preq.log_liks[i].len() != n {
                    return Err(fail(Some(union_times[i]), format!(
                        "internal error: the death check has {} of {n} particles' weights at this stop",
                        preq.log_liks[i].len())));
                }
                if let Some(p) = preq.log_liks[i].iter().position(|w| !w.is_finite()) {
                    return Err(fail(Some(union_times[i]), format!(
                        "particle {p} died after the forecast origin t = {origin} (a numerical \
                         failure of the step, such as a negative count, not epidemic extinction)")));
                }
            }
            for (k, &(si, ui)) in at.iter().enumerate() {
                let ys = &preq.per_stream_samples[ui][si];
                if let Some(p) = ys.iter().position(|y| !y.is_finite()) {
                    let hint = if obs_model.stream_uses_flow_projection(si) {
                        " (for example, an unregularized 0 / 0 flow ratio against n > 0 trials; \
                         regularize with stream-local flow bindings)"
                    } else {
                        ""
                    };
                    return Err(fail(Some(union_times[ui]), format!(
                        "particle {p}'s draw for stream '{}' is not finite ({}) — the observation \
                         kernel is undefined here{hint}",
                        names[si], ys[p])));
                }
                draws[k].extend_from_slice(ys);
                if let Some(ll) = held_out_log_liks[k].as_mut() {
                    let lls = preq.per_stream_held_out_log_liks.get(ui).and_then(|v| v.get(si))
                        .filter(|v| v.len() == n)
                        .ok_or_else(|| fail(Some(union_times[ui]), format!(
                            "internal error: the filter kept no held-out log-likelihood for stream '{}' \
                             at this target", names[si])))?;
                    if let Some(p) = lls.iter().position(|l| l.is_nan()) {
                        return Err(fail(Some(union_times[ui]), format!(
                            "particle {p}'s log-likelihood of the held-out value of stream '{}' is NaN",
                            names[si])));
                    }
                    ll.extend_from_slice(lls);
                }
            }
            if config.trace_pre_origin {
                pre_origin.push(pre_origin[0].clone());
            }
            last_assimilation.push(last_assimilation[0]);
            continue;
        }
        // Under the fit source, the draw's stored state as the forecast's
        // observation model holds it after the origin's stop, replicated.
        let checkpoint = match (ensemble, origin_stop) {
            (Some((_, e)), Some(stop)) => Some(fit_checkpoint(
                &e.draws()[d], stop, &obs_model, &plan, &slots, process.n_transitions(), &config,
                draw_seed(config.base_seed, d),
            ).map_err(|why| fail(Some(origin), why))?),
            _ => None,
        };
        let capture_for_fanout = if d == 0 && use_shared_fanout { shared_origin_stop } else { None };
        let run = |model: &MultiStreamObsModel, capture: Option<usize>| match (&checkpoint, origin_stop) {
            (Some(c), Some(stop)) => bootstrap_filter_from(&process, model, params, &smc, draw_seed(config.base_seed, d),
                &record_at, SwarmStart::At { stop, checkpoint: c }, None),
            _ => bootstrap_filter_from(&process, model, params, &smc, draw_seed(config.base_seed, d),
                &record_at, SwarmStart::InitialLaw, capture),
        };
        // A zero likelihood at stop `c`: the draw's weight is zero from it on
        // when the draws are reweighted and `c` lies after T; otherwise the
        // forecast fails.
        let zero_after_training = |c: usize| config.reweight && after_training(c);
        let run_res = match run(&obs_model, capture_for_fanout) {
            // If checkpoint capture failed because a non-assimilating origin stop
            // held dead particles, fall back to a normal uncaptured filter run.
            Err(sim::SimError::Validation(ref msg)) if capture_for_fanout.is_some() && msg.contains("dead particles") => {
                run(&obs_model, None)
            }
            other => other,
        };
        let (first, zero_at) = match run_res {
            Ok((r, captured)) => {
                if let (Some(stop), Some(cp)) = (capture_for_fanout, captured) {
                    if r.collapse.is_none() {
                        shared_cp = Some((stop, cp));
                    }
                }
                match r.collapse.as_ref() {
                    None => (r, None),
                    Some(c) if zero_after_training(c.obs_index) => {
                        let at = c.obs_index;
                        (r, Some(at))
                    }
                    Some(c) => return Err(fail(union_times.get(c.obs_index).copied(), format!("the filter collapsed: {c}"))),
                }
            }
            // After a zero likelihood the degeneracy check often stops the
            // filter a few stops later with no record. The same draw at the
            // same seed with every value from the stop it stopped at withheld
            // computes the same up to that stop, and records the zero.
            Err(e @ sim::SimError::PFDegenerate { obs_window: b, .. }) if config.reweight => {
                let again = union_times.get(b).map(|&t| withholding_from(t)).transpose()?.map(|m| run(&m, None));
                match again {
                    Some(Ok((r, _))) => match r.collapse.as_ref().map(|c| c.obs_index) {
                        Some(c) if c < b && zero_after_training(c) => (r, Some(c)),
                        _ => return Err(stopped(e)),
                    },
                    _ => return Err(stopped(e)),
                }
            }
            Err(e) => return Err(stopped(e)),
        };
        if zero_at.is_some_and(|c| c >= n_before) {
            return Err(fail(None, "internal error: a zero likelihood after the forecast origin".into()));
        }
        filters.push(crate::fit::draw_weights::DrawFilter::new(first.ll_increments[..n_before].to_vec(), zero_at));
        // A draw at weight zero contributes no sample to any target; its
        // targets are read from its filter with nothing assimilated from the
        // zero on, whose samples are those of states the rows before it
        // admit.
        let result = match zero_at {
            None => first,
            Some(c) => {
                let (r, _) = run(&withholding_from(union_times[c])?, None).map_err(stopped)?;
                if let Some(c) = &r.collapse {
                    return Err(fail(union_times.get(c.obs_index).copied(), format!(
                        "internal error: the filter with every value from its zero likelihood on withheld \
                         collapsed: {c}")));
                }
                r
            }
        };
        let preq = result.prequential
            .ok_or_else(|| fail(None, "internal error: no prequential record".into()))?;
        // After the origin every cell is a row with no value the filter
        // assimilates (a hole or a held-out value), whose joint
        // log-likelihood is 0 for a live particle; a dead particle's
        // log-weight is −∞. So any −∞ after the origin is a death.
        for &i in &after_origin {
            // An unselected stop's record is empty, and an empty record would
            // pass this check without looking: refuse rather than go blind.
            if preq.log_liks[i].len() != n {
                return Err(fail(Some(union_times[i]), format!(
                    "internal error: the death check has {} of {n} particles' weights at this stop",
                    preq.log_liks[i].len())));
            }
            if let Some(p) = preq.log_liks[i].iter().position(|w| !w.is_finite()) {
                return Err(fail(Some(union_times[i]), format!(
                    "particle {p} died after the forecast origin t = {origin} (a numerical \
                     failure of the step, such as a negative count, not epidemic extinction)")));
            }
        }
        for (k, &(si, ui)) in at.iter().enumerate() {
            let ys = &preq.per_stream_samples[ui][si];
            if let Some(p) = ys.iter().position(|y| !y.is_finite()) {
                let hint = if obs_model.stream_uses_flow_projection(si) {
                    " (for example, an unregularized 0 / 0 flow ratio against n > 0 trials; \
                     regularize with stream-local flow bindings)"
                } else {
                    ""
                };
                return Err(fail(Some(union_times[ui]), format!(
                    "particle {p}'s draw for stream '{}' is not finite ({}) — the observation \
                     kernel is undefined here{hint}",
                    names[si], ys[p])));
            }
            draws[k].extend_from_slice(ys);
            if let Some(ll) = held_out_log_liks[k].as_mut() {
                // The stop holds this target's held-out value, so the filter
                // kept its scoring likelihood there for every particle.
                let lls = preq.per_stream_held_out_log_liks.get(ui).and_then(|v| v.get(si))
                    .filter(|v| v.len() == n)
                    .ok_or_else(|| fail(Some(union_times[ui]), format!(
                        "internal error: the filter kept no held-out log-likelihood for stream '{}' \
                         at this target", names[si])))?;
                if let Some(p) = lls.iter().position(|l| l.is_nan()) {
                    return Err(fail(Some(union_times[ui]), format!(
                        "particle {p}'s log-likelihood of the held-out value of stream '{}' is NaN",
                        names[si])));
                }
                ll.extend_from_slice(lls);
            }
            if let Some(e) = expected.as_mut() {
                let anc = result.ancestry.as_ref()
                    .ok_or_else(|| fail(None, "internal error: no ancestry record".into()))?;
                e[k].extend(anc.projections[ui].iter().map(|per_stream| per_stream[si]));
            }
        }
        if config.trace_pre_origin {
            pre_origin.push(pre_origin_trace(&before_origin, &union_times, &result.ll_increments,
                &result.ess_trace, &preq, n).map_err(|e| fail(None, e))?);
        }
        // `ess_trace` holds each stop's ESS after the weights are set and
        // before the resampling call.
        last_assimilation.push(before_origin.iter().rev().find(|&&i| obs_model.assimilates_at(i))
            .map(|&i| LastAssimilation { time: union_times[i], ess: result.ess_trace[i] }));
        if let Some(o) = origin_states.as_mut() {
            let anc = result.ancestry.as_ref()
                .ok_or_else(|| fail(None, "internal error: no ancestry record".into()))?;
            let last = *before_origin.last()
                .ok_or_else(|| fail(None, "internal error: no stop at or before the origin".into()))?;
            o.push((anc.states[last].clone(), anc.log_weights[last].clone()));
        }
    }
    let computed = match ensemble {
        None => StateComputed::Filter { n_particles: n, last_assimilation },
        Some((_, e)) => StateComputed::Fit { counts: e.counts(), digest: e.digest().to_string(), replicates: n },
    };
    Ok(Forecast {
        plan, state, n_draws, n_particles: n, binomial: config.binomial, draws,
        held_out_log_liks, not_scored: held_out.not_scored.clone(), expected, pre_origin,
        computed, origin_states,
        ratios: OriginRatios { stops: union_times[..n_before].to_vec(), updates, filters },
    })
}

/// Run a single forward particle-filter pass per unique parameter vector across
/// `origins` (strictly ascending), capturing an [`OriginCheckpoint`] at every
/// origin without restarting from `t_start`.
///
/// Returns one entry per origin (`out[origin_idx]`): `Some(checkpoints)` when
/// every parameter draw succeeded cleanly through that origin (so
/// [`fixed_origin_forecast`] can resume directly via
/// [`OriginInputs::FilterCheckpoints`]), or `None` if a draw collapsed or could
/// not capture a live checkpoint at that origin (letting the caller fall back to
/// a standard per-origin filter with full collapse diagnostics).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rolling_checkpoints(
    compiled: Arc<sim::CompiledModel>,
    full_streams: &[ObsStream],
    origins: &[f64],
    unique_param_sets: &[Vec<f64>],
    n_particles: usize,
    dt: f64,
    base_seed: u64,
    binomial: sim::rng::BinomialAlgorithm,
) -> Result<Vec<Option<Vec<OriginCheckpoint>>>, String> {
    if origins.is_empty() || unique_param_sets.is_empty() {
        return Ok(vec![None; origins.len()]);
    }
    let max_origin = *origins.last().expect("non-empty origins");
    let t_start = compiled.model.simulation.t_start;
    let trimmed_streams: Vec<ObsStream> = full_streams
        .iter()
        .map(|s| {
            let keep = s.rows.iter().take_while(|r| r.measures.end() <= max_origin + TIME_TIE_EPS).count();
            let mut trimmed = s.clone();
            trimmed.truncate_rows(keep);
            trimmed
        })
        .collect();
    let specs = crate::fit::runner::stream_specs_from_obs_streams(&trimmed_streams);
    let (bound, _report) = BoundObs::bind(t_start, specs)
        .map_err(|r| format!("rolling conditioning rows do not bind:\n{}", r.render()))?;
    let obs_model = MultiStreamObsModel::new(bound, compiled.clone())
        .map_err(|e| format!("rolling observation model construction failed: {e:?}"))?;
    let n_union = obs_model.n_observations();
    let union_times: Vec<f64> = (0..n_union).map(|i| obs_model.obs_time(i)).collect();
    let slots: Vec<String> = obs_model.incidence_streams().into_iter().map(|(n, _)| n).collect();

    let mut capture_stops: Vec<usize> = Vec::with_capacity(origins.len());
    for &orig in origins {
        let stop = (0..n_union)
            .rev()
            .find(|&i| (union_times[i] - orig).abs() <= TIME_TIE_EPS)
            .ok_or_else(|| format!("internal error: rolling pass found no observation stop at origin t = {orig}"))?;
        capture_stops.push(stop);
    }

    crate::fit::methods::check_model_capabilities(
        crate::run_meta::InferenceBackend::ChainBinomial,
        &compiled,
    )?;
    let process = ChainBinomialProcess::new(compiled);
    // Keep `record_prequential = true` with an empty `PrequentialStops` so
    // `prequential_rngs` advance identically to standalone `fixed_origin_forecast`
    // while allocating zero prequential sample/loglik buffers.
    let smc = SMCConfig {
        n_particles,
        dt,
        t_start,
        skip_first_obs_from_loglik: false,
        record_ancestry: false,
        path_recording: Default::default(),
        record_prequential: true,
        record_predictions: false,
        record_stream_means: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial,
    };
    let empty_record = PrequentialStops::only(std::iter::empty());

    let mut per_origin: Vec<Option<Vec<OriginCheckpoint>>> =
        vec![Some(Vec::with_capacity(unique_param_sets.len())); origins.len()];

    for (d, params) in unique_param_sets.iter().enumerate() {
        let res = bootstrap_filter_capturing(
            &process,
            &obs_model,
            params,
            &smc,
            draw_seed(base_seed, d),
            &empty_record,
            SwarmStart::InitialLaw,
            &capture_stops,
        );
        match res {
            Ok((pf_res, cps)) => {
                let collapse_at = pf_res.collapse.as_ref().map(|c| c.obs_index);
                for (j, (stop, cp)) in cps.into_iter().enumerate() {
                    if collapse_at.is_some_and(|c| c <= stop) {
                        per_origin[j] = None;
                        continue;
                    }
                    let last_assim = (0..=stop)
                        .rev()
                        .find(|&i| obs_model.assimilates_at(i))
                        .map(|i| LastAssimilation { time: union_times[i], ess: pf_res.ess_trace[i] });
                    if let Some(vec) = per_origin[j].as_mut() {
                        vec.push(OriginCheckpoint {
                            stop,
                            checkpoint: cp,
                            ll_increments: pf_res.ll_increments[..=stop].to_vec(),
                            last_assimilation: last_assim,
                            slots: slots.clone(),
                        });
                    }
                }
            }
            Err(_) => {
                // Any draw failing during the full rolling pass disables
                // precomputed checkpoints so each origin runs its own exact
                // failure/collapse reporting path.
                per_origin.fill(None);
                break;
            }
        }
    }

    Ok(per_origin)
}

/// The swarm draw `draw` starts from under the fit source: `config.n_particles`
/// replicates of its stored state, rebased onto the forecast's observation
/// model at the origin's stop `stop` (the targets can open a period there that
/// the fit's model kept open), with the random streams a fresh filter at
/// `seed` holds. Refused when a target that begins before the origin reads a
/// slot whose bin opened at another time: the bin would count flow from
/// outside the target.
#[allow(clippy::too_many_arguments)]
fn fit_checkpoint(
    draw: &crate::fit::origin_ensemble::OriginDraw,
    stop: usize,
    obs_model: &MultiStreamObsModel,
    plan: &ForecastPlan,
    slots: &[String],
    n_transitions: usize,
    config: &DriverConfig,
    seed: u64,
) -> Result<SwarmCheckpoint, String> {
    let state = draw.state.clone().with_resets_of(obs_model, stop)
        .map_err(|e| format!("the restart state stored for {}: {e}", draw.draw.describe()))?;
    for t in plan.targets() {
        let Measures::Period(p) = t.measures else { continue };
        if p.start() >= plan.origin() - TIME_TIE_EPS {
            continue;
        }
        let owned_slots = obs_model.stream_slot_names(&t.stream);
        if let Some(bin) = state.bins.iter().find(|b| owned_slots.contains(&b.slot) && (b.opened_at - p.start()).abs() > TIME_TIE_EPS) {
            return Err(format!(
                "the target of '{}' beginning at t = {} began before the origin t = {}, and the state the fit \
                 stored for {} holds that stream's flow since t = {}; a forecast from the fit's states reads such \
                 a target only from a bin that opened where it begins. Forecast with --state-source filter",
                t.stream, p.start(), plan.origin(), draw.draw.describe(), bin.opened_at));
        }
    }
    SwarmCheckpoint::replicate(&state, config.n_particles, slots, n_transitions, seed, config.binomial)
        .map_err(|e| format!("the restart state stored for {}: {e}", draw.draw.describe()))
}

/// The [`PreOriginTrace`] of one draw's filter over the stops `before`.
fn pre_origin_trace(
    before: &[usize],
    union_times: &[f64],
    ll_increments: &[f64],
    ess_trace: &[f64],
    preq: &sim::inference::particle_filter::PrequentialRecorded,
    n_particles: usize,
) -> Result<PreOriginTrace, String> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for &i in before {
        // A stop the filter kept no record of would hash as nothing, and the
        // check on the arms would pass vacuously there.
        if preq.log_liks[i].len() != n_particles {
            return Err(format!(
                "internal error: the filter kept no per-particle record at stop {i} before the \
                 origin, which the check on scenario arms reads"));
        }
        for v in preq.log_liks[i].iter()
            .chain(preq.per_stream_log_liks[i].iter().flatten())
            .chain(preq.per_stream_samples[i].iter().flatten())
        {
            h.update(v.to_bits().to_le_bytes());
        }
    }
    Ok(PreOriginTrace {
        times: before.iter().map(|&i| union_times[i]).collect(),
        ll_increments: before.iter().map(|&i| ll_increments[i]).collect(),
        ess: before.iter().map(|&i| ess_trace[i]).collect(),
        particles: h.finalize().into(),
    })
}

/// Where the driver may read `stream` at `end`: its index and the union index
/// of a declared period of that stream ending at `end` that carries no value.
/// Anything else is refused: a stream's running total resets only where a
/// declared period starts, so a reading at a time that ends no declared period
/// would include flow from before the period meant (§1.3), and a reading
/// at an observed row would predict what the filter already assimilated.
pub(crate) fn declared_read(
    obs_model: &MultiStreamObsModel,
    names: &[String],
    stream: &str,
    end: f64,
) -> Result<(usize, usize), ForecastFailure> {
    let si = names.iter().position(|n| n == stream)
        .ok_or_else(|| setup(format!("stream '{stream}' is not bound")))?;
    let ui = (0..obs_model.n_observations())
        .find(|&i| (obs_model.obs_time(i) - end).abs() <= TIME_TIE_EPS)
        // A declared period carrying no value the filter assimilates: a hole,
        // or a held-out value (D79), which the filter treats as one.
        .filter(|&i| match obs_model.cell_state(si, i) {
            ObsCellState::Hole | ObsCellState::HeldOut { .. } => true,
            ObsCellState::Scored { .. } | ObsCellState::NotScheduled => false,
        })
        .ok_or_else(|| setup(format!(
            "a prediction of stream '{stream}' at t = {end} was requested, but no declared \
             period of that stream with no value ends there; only the forecast plan \
             declares the periods a forecast reads")))?;
    Ok((si, ui))
}

/// The conditioning rows: the rows of each stream handed to the filter, which
/// must be the prefix `expected` records for the stream, the plan's
/// conditioning rows, for every stream it records, and end at or before the
/// origin.
fn conditioning(plan: &ForecastPlan, training: &[ObsStream], expected: &[RowPrefix]) -> Result<StateConditioning, ForecastFailure> {
    let mut rows = Vec::with_capacity(training.len());
    let mut through = f64::NEG_INFINITY;
    let mut valued_through: Option<f64> = None;
    for s in training {
        let digest = row_digest(&s.rows).map_err(setup)?;
        let recorded = expected.iter().find(|p| p.stream == s.name);
        if recorded.map(|p| (p.rows, p.digest)) != Some((s.rows.len(), digest)) {
            return Err(setup(format!(
                "internal error: the rows of stream '{}' handed to the filter are not the \
                 prediction's conditioning rows", s.name)));
        }
        for r in &s.rows {
            through = through.max(r.measures.end());
            if matches!(r.cell, Some(sim::inference::ObsCell::Scalar(_))) {
                valued_through = Some(valued_through.map_or(r.measures.end(), |e| e.max(r.measures.end())));
            }
        }
        rows.push(RowPrefix { stream: s.name.clone(), rows: s.rows.len(), digest });
    }
    // Every stream the fit bound conditions the state, whether or not the
    // plan gave it targets: one left out would leave its rows unassimilated.
    if let Some(p) = expected.iter().find(|p| !training.iter().any(|s| s.name == p.stream)) {
        return Err(setup(format!(
            "internal error: stream '{}', which the fit bound, was not handed to the filter; \
             every bound stream conditions the forecast", p.stream)));
    }
    if through > plan.origin() + TIME_TIE_EPS {
        return Err(setup(format!(
            "internal error: a conditioning row ends at {through}, after the origin {}",
            plan.origin())));
    }
    Ok(StateConditioning { through, valued_through, rows })
}

/// Each training stream's spec with its targets appended as rows carrying no
/// value the filter assimilates: a hole, or the target's held-out value as a
/// held-out cell (D79).
fn specs_with_targets(
    plan: &ForecastPlan,
    training: &[ObsStream],
    held_out: &HeldOutValues,
) -> Result<Vec<StreamSpec>, ForecastFailure> {
    let mut specs = crate::fit::runner::stream_specs_from_obs_streams(training);
    for spec in &mut specs {
        let name = spec.ir_model.name.clone();
        // An empty aux list means the stream reads no data column; `bind`
        // sizes it. A stream that reads one gains, per target, the target's
        // design values (D81), which the observation model reads to draw the
        // prediction and to score a held-out value. They come from the plan,
        // never from a held-out outcome.
        if spec.aux.is_empty() && plan.targets_of(&name).any(|t| !t.design.is_empty()) {
            spec.aux = vec![Vec::new(); spec.observations.len()];
        }
        let sized_aux = !spec.aux.is_empty();
        for (k, t) in plan.targets().iter().enumerate().filter(|(_, t)| t.stream == name) {
            match (&mut spec.times, t.measures) {
                (StreamTimes::Intervals(ps), Measures::Period(p)) => {
                    ps.push(Period::new(p.start(), p.stop()).map_err(setup)?);
                }
                (StreamTimes::Instants(ts), Measures::Instant(x)) => ts.push(x),
                _ => return Err(setup(format!(
                    "internal error: a target of '{name}' does not match what its rows measure"))),
            }
            spec.observations.push(held_out.at(k).map(sim::inference::ObsCell::HeldOut));
            if sized_aux {
                spec.aux.push(t.design.clone());
            }
        }
    }
    Ok(specs)
}

/// Raise `model`'s run extent to the plan's latest target end (D49), so the
/// filter admits the target rows and the effect plan is built to that end.
/// Nothing else is extended: a schedule with its own end keeps it.
pub(crate) fn extend_run(model: &mut ir::Model, plan: &ForecastPlan) {
    let end = plan.run_end();
    if end > model.simulation.t_end {
        model.simulation.t_end = end;
    }
}

/// What a design mismatch does to a target's score.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mismatch {
    /// The target is not scored, and the reason is recorded: the held-out
    /// rows a prediction reads, which never refuse the prediction.
    NotScored,
    /// The score is refused before anything is scored or written: the
    /// outcomes `camdl score` binds.
    Refused,
}

/// Why the target `t` is not scored against the outcome row `row`, if it is
/// not: a forecast of the outcome under a different design is a forecast of
/// another quantity, so the row must have every design value the target
/// read, equal as the numbers the likelihood reads (both are parsed by the
/// stream's reader, so `40` and `40.0` are equal). The observed values are
/// never put into the forecast. `source` is the stream's source, as
/// `--design` names it, and `provenance` the design's stated provenance.
fn design_mismatch(
    t: &super::forecast_plan::Target,
    row: &super::observed_rows::ObservedRow,
    source: &str,
    provenance: Option<crate::args::types::Availability>,
) -> Option<String> {
    use crate::quantile::{fmt_time, fmt_value};
    let span = match t.measures {
        super::observed_rows::Measures::Period(p) => format!("[{}, {})", fmt_time(p.start()), fmt_time(t.measures.end())),
        super::observed_rows::Measures::Instant(x) => format!("t = {}", fmt_time(x)),
    };
    let read = |c: &str, v: f64| format!("{c} = {}", fmt_value(v));
    let differs: Vec<(String, String)> = t
        .design
        .iter()
        .filter_map(|(c, planned)| match row.design.iter().find(|(k, _)| k == c) {
            Some((_, observed)) if observed == planned => None,
            Some((_, observed)) => Some((read(c, *planned), read(c, *observed))),
            None => Some((read(c, *planned), format!("no value of {c}"))),
        })
        .collect();
    (!differs.is_empty()).then(|| {
        let planned: Vec<&str> = differs.iter().map(|(p, _)| p.as_str()).collect();
        let observed: Vec<&str> = differs.iter().map(|(_, o)| o.as_str()).collect();
        format!(
            "the forecast of '{}' for {span} read {} from its design{}, and the outcome row was observed with {}. \
             A forecast under other design values is not scored against it. To score a forecast of what was \
             performed, predict with --design {source}=FILE giving the values the outcome rows were observed \
             under, stated --design-provenance {source}=realised, and score that forecast.",
            t.stream,
            planned.join(", "),
            match provenance {
                Some(a) => format!(" (stated {})", a.as_str()),
                None => String::new(),
            },
            observed.join(", ")
        )
    })
}

#[cfg(test)]
#[path = "forecast_driver_tests.rs"]
mod tests;
