//! The reweighting measurement's access to the one-step prediction
//! (`tests/external/reweighting_oracle/gen/measure.py`,
//! `docs/dev/notes/2026-11-28-reweighting-measurement.md`).
//!
//! The measurement predicts from parameter draws that no fit produced: 200
//! values of the transmission rate drawn from the exact training posterior
//! of the oracle's 20-person epidemic. `camdl predict` takes its draws from a
//! stored fit, so this module hands such draws to the components
//! `one_step_bands` calls: the filter each draw runs ([`bootstrap_filter`]
//! with the configuration `one_step_bands` builds), the pool and its rule for
//! a zero likelihood ([`pool_one_step_draws`]), the ratios and their
//! smoothing ([`one_step_ratios`], [`DrawRatios::per_stop`]), and the
//! mixture each row is banded and scored from ([`PooledOneStep::mixture`],
//! [`Mixture`]). What it builds itself is the observation model of one data
//! file, which `one_step_bands` builds from a fit's configuration; the test
//! `the_harness_predicts_as_camdl_predict_does` in
//! `predict_command/reweight_tests.rs` shows the two agree on a PMMH fit.
//!
//! The error the measurement reads is a divergence over the whole support of
//! the weekly count, so it needs the predictive probability of every count,
//! not of the observed one alone. The density of a value at a particle is
//! what the filter's scoring likelihood computes for a held-out value: each
//! count `k` is bound as the held-out value of a copy of the stream (a
//! "probe"), which the filter evaluates at every particle and never
//! assimilates. A second filter of the draw, with the probes, runs on the
//! same seed; every run checks that it assimilates exactly what the first
//! does (the same increments, the same dead particles, the same density of
//! the observed value at every particle), and every stop checks that the
//! mixture of the probes' densities at the observed count is the score
//! [`Mixture::log_scores`] gives it.

use std::sync::Arc;

use sim::inference::multi_stream_obs::StreamProjection;
use sim::inference::traits::SMCConfig;
use sim::inference::{bootstrap_filter, BoundObs, ChainBinomialProcess, MultiStreamObsModel, ObsCell};

use super::{one_step_ratios, pool_one_step_draws, withholding_from, AfterTraining, FilterStop, PoolDraw, TreatmentKind, ZeroLikelihood};
use crate::fit::mixture::{LogScores, Survival};
use crate::fit::predicted_from::WeightsAt;
use crate::fit::prediction_request::ParameterUpdate;
use crate::fit::runner::ObsStream;

/// One data file of the oracle's model, bound as `one_step_bands` binds a
/// fit's observed series, with the probes of the counts `0..support`.
pub(crate) struct Harness {
    compiled: Arc<sim::CompiledModel>,
    /// The observed stream, every row with its value.
    streams: Vec<ObsStream>,
    /// The observed stream, then one probe per count, holding the count as
    /// a held-out value at every row.
    probed: Vec<ObsStream>,
    support: usize,
    training_extent: f64,
    dt: f64,
    binomial: sim::rng::BinomialAlgorithm,
    /// The model's parameters with the fixed values set; the estimated one is
    /// set per draw.
    base_params: Vec<f64>,
    estimated: usize,
}

/// What one prediction from the draws gave at each stop of its filter.
pub(crate) struct Prediction {
    pub obs_times: Vec<f64>,
    /// Per draw, its filter's likelihood increment at each stop and the stop
    /// at which it gave a row zero likelihood, if it did.
    pub increments: Vec<Vec<f64>>,
    pub zero_at: Vec<Option<usize>>,
    pub stops: Vec<Stop>,
}

/// The prediction of the row at one stop.
pub(crate) struct Stop {
    pub weights: WeightsAt,
    /// `log P̂(k)` for `k = 0..support`: the survivor-conditional density of
    /// the row's mixture at each count.
    pub log_predictive: Vec<f64>,
    /// The row's log scores at its observed value, as `camdl predict` scores
    /// it.
    pub observed: LogScores,
    /// The band `camdl predict` writes for the row.
    pub band: Vec<f64>,
    pub survival: Survival,
}

/// A draw's probe densities, kept per stop: per count, the log of the sum
/// over its live particles of the count's density, and its particle counts;
/// and the observed value's density at every particle with the dead mask,
/// for the score of the observed value.
struct ProbeRecord {
    increments: Vec<f64>,
    log_sums: Vec<Vec<f64>>,
    live: Vec<usize>,
    particles: Vec<usize>,
    observed: Vec<Vec<f64>>,
    dead: Vec<Vec<bool>>,
}

impl Harness {
    /// The model `model` with `fixed` values, its parameter `estimated`
    /// left to the draws, and its one observation stream read from
    /// `data_path`, of which the rows ending at or before `training_extent`
    /// are the training rows. The model is compiled with `estimated` at
    /// `seed_value`, as `camdl predict` compiles it at its first draw; each
    /// draw sets its own value.
    pub(crate) fn new(
        model: &ir::Model,
        fixed: &[(String, f64)],
        estimated: &str,
        seed_value: f64,
        data_path: &str,
        training_extent: f64,
        support: usize,
        binomial: sim::rng::BinomialAlgorithm,
    ) -> Result<Harness, String> {
        let mut seeded = model.clone();
        for p in &mut seeded.parameters {
            let value = if p.name == estimated { Some(seed_value) } else { fixed.iter().find(|(n, _)| *n == p.name).map(|(_, v)| *v) };
            if let Some(v) = value {
                p.value = p.value.with_value(v);
            }
        }
        let model = &seeded;
        let compiled = Arc::new(
            sim::CompiledModel::new(model.clone())
                .map_err(|e| format!("compiling the model: {e:?}"))?
                .with_eval_settings(crate::env::eval_settings(false)),
        );
        let dt = model.simulation.dt.ok_or("the harness runs a model that declares its step")?;
        let [obs_model] = model.observations.as_slice() else {
            return Err(format!("the harness binds one observation stream; the model has {}", model.observations.len()));
        };
        let opts = crate::caltime_load::TimeOpts {
            origin: model.origin.as_deref(),
            time_unit: &model.time_unit,
            dt,
            t_start: model.simulation.t_start,
            format: crate::caltime_load::TimeFormat::Auto,
        };
        let rows = crate::fit::runner::load_observations(data_path, obs_model, &[obs_model], &opts)?;
        let stream = |name: String, rows: Vec<crate::fit::observed_rows::ObservedRow>| -> Result<ObsStream, String> {
            let mut ir = obs_model.clone();
            ir.name = name.clone();
            let projection = StreamProjection::from_ir(&obs_model.projection, &compiled, &name)?;
            let times = crate::pfilter::stream_times_of_rows(obs_model, &rows, data_path, &opts)?;
            let (data, cells, aux) = crate::fit::runner::observation_columns(&rows);
            Ok(ObsStream { name, projection, obs_model_ir: ir, data, cells, aux, times, rows })
        };
        let observed = stream(obs_model.name.clone(), rows.clone())?;
        let mut probed = vec![observed.clone()];
        for k in 0..support {
            let held: Vec<_> = rows
                .iter()
                .map(|r| crate::fit::observed_rows::ObservedRow { cell: Some(ObsCell::HeldOut(k as f64)), ..r.clone() })
                .collect();
            probed.push(stream(format!("probe_{k}"), held)?);
        }
        crate::fit::methods::check_model_capabilities(crate::run_meta::InferenceBackend::ChainBinomial, &compiled)?;
        let mut base_params = compiled.default_params.clone();
        for (name, value) in fixed {
            let &i = compiled.param_index.get(name.as_str()).ok_or_else(|| format!("no parameter `{name}`"))?;
            base_params[i] = *value;
        }
        let &estimated = compiled.param_index.get(estimated).ok_or_else(|| format!("no parameter `{estimated}`"))?;
        Ok(Harness { compiled, streams: vec![observed], probed, support, training_extent, dt, binomial, base_params, estimated })
    }

    fn obs_model(&self, streams: &[ObsStream]) -> Result<MultiStreamObsModel, String> {
        let specs = crate::fit::runner::stream_specs_from_obs_streams(streams);
        let (bound, _report) = BoundObs::bind(self.compiled.model.simulation.t_start, specs)
            .map_err(|report| format!("observation data invalid:\n{}", report.render()))?;
        MultiStreamObsModel::new(bound, self.compiled.clone()).map_err(|e| format!("observation model construction failed: {e:?}"))
    }

    /// The one-step prediction from draws whose estimated parameter takes
    /// `values`, draw `m` from chain `chain_of_draw[m]`, at `n_particles`
    /// particles from `base_seed`, under `policy`. The outer error is a defect
    /// of the harness (its probes disagree with the filter); the inner one is
    /// the prediction's refusal, which `camdl predict` would print.
    pub(crate) fn predict(
        &self,
        values: &[f64],
        chain_of_draw: &[Option<usize>],
        n_particles: usize,
        base_seed: u64,
        policy: ParameterUpdate,
    ) -> Result<Result<Prediction, String>, String> {
        let plain = self.obs_model(&self.streams)?;
        let probed = self.obs_model(&self.probed)?;
        let process = ChainBinomialProcess::new(self.compiled.clone());
        // The configuration of `one_step_bands`.
        let smc_config = SMCConfig {
            n_particles,
            dt: self.dt,
            t_start: self.compiled.model.simulation.t_start,
            skip_first_obs_from_loglik: false,
            record_ancestry: false,
            path_recording: Default::default(),
            record_prequential: true,
            record_predictions: false,
            record_stream_means: false,
            max_substeps: sim::inference::degeneracy::ITER_BUDGET,
            binomial: self.binomial,
        };
        let param_sets: Vec<Vec<f64>> = values
            .iter()
            .map(|&v| {
                let mut p = self.base_params.clone();
                p[self.estimated] = v;
                p
            })
            .collect();
        let zero = ZeroLikelihood {
            training_extent: self.training_extent,
            after_training: match policy {
                ParameterUpdate::Fixed => AfterTraining::FailFixed,
                ParameterUpdate::ImportanceReweight => AfterTraining::WeightZero,
            },
        };
        let mut records: Vec<Option<ProbeRecord>> = (0..values.len()).map(|_| None).collect();
        let mut defect: Option<String> = None;
        let draws: Vec<PoolDraw> = chain_of_draw.iter().enumerate().map(|(m, &chain)| PoolDraw { chain, name: format!("draw {m} of the harness") }).collect();
        let stops = FilterStop::of(&plain);
        let pooled = pool_one_step_draws(&param_sets, &draws, &stops, &[], base_seed, zero, |d, params, seed, withheld| {
            let (result, with_probes) = match withheld {
                None => (
                    bootstrap_filter(&process, &plain, params, &smc_config, seed),
                    bootstrap_filter(&process, &probed, params, &smc_config, seed),
                ),
                Some(b) => {
                    let from = plain.obs_time(b);
                    let w_plain = withholding_from(&self.streams, from, &self.compiled).map_err(sim::SimError::Validation)?;
                    let w_probed = withholding_from(&self.probed, from, &self.compiled).map_err(sim::SimError::Validation)?;
                    (
                        bootstrap_filter(&process, &w_plain, params, &smc_config, seed),
                        bootstrap_filter(&process, &w_probed, params, &smc_config, seed),
                    )
                }
            };
            match (&result, &with_probes) {
                (Ok(r), Ok(p)) => match probe_record(r, p, self.support) {
                    Ok(rec) => records[d] = Some(rec),
                    Err(e) => {
                        defect.get_or_insert(format!("draw {d}: {e}"));
                    }
                },
                (Err(_), Err(_)) => {}
                (Ok(_), Err(e)) | (Err(e), Ok(_)) => {
                    defect.get_or_insert(format!("draw {d}: one of the two filters failed: {e}"));
                }
            }
            result
        });
        if let Some(e) = defect {
            return Err(format!("the probes disagree with the filter: {e}"));
        }
        let pool = match pooled {
            Ok(p) => p,
            Err(refusal) => return Ok(Err(refusal)),
        };
        // A draw at weight zero after a row holds no state of a later row's
        // mixture, as the pool and the score's records hold it.
        let mut kept: Vec<ProbeRecord> = Vec::with_capacity(records.len());
        for (rec, filter) in records.into_iter().zip(&pool.filters) {
            let mut rec = rec.ok_or("internal error: a pooled draw has no probe record")?;
            if let Some(c) = filter.zero_at() {
                for ti in c + 1..rec.dead.len() {
                    rec.dead[ti].iter_mut().for_each(|x| *x = true);
                    rec.live[ti] = 0;
                }
            }
            kept.push(rec);
        }
        let obs_times = pool.obs_times.clone();
        let increments: Vec<Vec<f64>> = kept.iter().map(|r| r.increments.clone()).collect();
        let ratios = match one_step_ratios(
            &self.streams,
            &obs_times,
            self.training_extent,
            TreatmentKind::Posterior,
            policy,
            pool.filters.clone(),
            chain_of_draw,
        )
        .and_then(|r| r.per_stop())
        {
            Ok(w) => w,
            Err(refusal) => return Ok(Err(refusal)),
        };
        let mut stops = Vec::with_capacity(obs_times.len());
        for (ti, weights) in ratios.into_iter().enumerate() {
            let stop = (|| -> Result<Stop, String> {
                let mixture = pool.mixture(ti, &weights)?;
                let band = mixture.sample(&pool.cell(0, ti))?.band()?;
                // The score's mixture: every draw in draw order, as
                // `one_step_scored` builds it.
                let masks: Vec<&[bool]> = kept.iter().map(|r| r.dead[ti].as_slice()).collect();
                let w = weights.sample_weights(kept.len())?;
                let scored = crate::fit::mixture::Mixture::new(&w, &masks)?;
                let live_ll: Vec<f64> = kept
                    .iter()
                    .flat_map(|r| r.observed[ti].iter().zip(&r.dead[ti]).filter(|(_, &x)| !x).map(|(&l, _)| l))
                    .collect();
                let observed = scored.log_scores(&live_ll)?;
                Ok(Stop { log_predictive: log_predictive(&kept, w.as_slice(), ti, self.support), weights, observed, band, survival: mixture.survival() })
            })();
            match stop {
                Ok(s) => stops.push(s),
                Err(refusal) => return Ok(Err(format!("the row at t = {}: {refusal}", obs_times[ti]))),
            }
        }
        // The probes' mixture at the observed count is the row's score.
        let observed = &self.streams[0].rows;
        for (ti, s) in stops.iter().enumerate() {
            let Some(row) = observed.iter().find(|r| (r.measures.end() - obs_times[ti]).abs() <= crate::OBS_SNAP_EPS) else { continue };
            let Some(ObsCell::Scalar(y)) = row.cell else { continue };
            let k = y as usize;
            let (a, b) = (s.log_predictive[k], s.observed.given_survival);
            let agree = a == b || (a - b).abs() <= 1e-9 * b.abs().max(1.0);
            if !agree {
                return Err(format!("t = {}: the probes' mixture at the observed count {k} is {a}, the row's score {b}", obs_times[ti]));
            }
        }
        Ok(Ok(Prediction {
            obs_times,
            increments,
            zero_at: pool.filters.iter().map(|f| f.zero_at()).collect(),
            stops,
        }))
    }
}

/// The probe record of a draw whose filter without probes returned `plain`
/// and with them `probed`, after checking that the two assimilated the same.
fn probe_record(
    plain: &sim::inference::particle_filter::PFilterResult,
    probed: &sim::inference::particle_filter::PFilterResult,
    support: usize,
) -> Result<ProbeRecord, String> {
    let same = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    if !same(&plain.ll_increments, &probed.ll_increments) {
        return Err(format!("increments {:?} and {:?}", plain.ll_increments, probed.ll_increments));
    }
    if plain.collapse.as_ref().map(|c| c.obs_index) != probed.collapse.as_ref().map(|c| c.obs_index) {
        return Err("the stops of a zero likelihood differ".into());
    }
    let (pa, pb) = match (&plain.prequential, &probed.prequential) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("no prequential record".into()),
    };
    if pa.dead != pb.dead {
        return Err("the dead particles differ".into());
    }
    let n_stops = pa.obs_times.len();
    let mut rec = ProbeRecord {
        increments: plain.ll_increments.clone(),
        log_sums: Vec::with_capacity(n_stops),
        live: Vec::with_capacity(n_stops),
        particles: Vec::with_capacity(n_stops),
        observed: Vec::with_capacity(n_stops),
        dead: pa.dead.clone(),
    };
    for ti in 0..n_stops {
        let dead = &pa.dead[ti];
        let observed = pa.per_stream_log_liks.get(ti).and_then(|s| s.first()).cloned().unwrap_or_default();
        if !same(&observed, pb.per_stream_log_liks.get(ti).and_then(|s| s.first()).map_or(&[][..], Vec::as_slice)) {
            return Err(format!("the observed value's densities differ at stop {ti}"));
        }
        let held = pb.per_stream_held_out_log_liks.get(ti).map_or(&[][..], Vec::as_slice);
        let sums: Vec<f64> = (0..support)
            .map(|k| {
                let live: Vec<f64> =
                    held.get(k + 1).map_or(&[][..], Vec::as_slice).iter().zip(dead).filter(|(_, &x)| !x).map(|(&l, _)| l).collect();
                numerics::log_sum_exp(&live)
            })
            .collect();
        if held.len() != support + 1 && !observed.is_empty() {
            return Err(format!("stop {ti} holds {} held-out streams for {support} probes", held.len().saturating_sub(1)));
        }
        rec.log_sums.push(sums);
        rec.live.push(dead.iter().filter(|&&x| !x).count());
        rec.particles.push(dead.len());
        rec.observed.push(observed);
    }
    Ok(rec)
}

/// `log P̂(k)` at stop `ti` for every count: the survivor-conditional density
/// of the mixture of the draws at parameter weights `w`, each live particle of
/// draw `m` at weight `w_m / N_m` normalised over the live particles, as
/// [`crate::fit::mixture::Mixture`] weighs its states.
fn log_predictive(records: &[ProbeRecord], w: &[f64], ti: usize, support: usize) -> Vec<f64> {
    let terms: Vec<(f64, &ProbeRecord)> =
        w.iter().zip(records).filter(|(&wm, r)| wm > 0.0 && r.live[ti] > 0).map(|(&wm, r)| ((wm / r.particles[ti] as f64).ln(), r)).collect();
    let mass: f64 = terms.iter().map(|(lu, r)| lu.exp() * r.live[ti] as f64).sum();
    (0..support)
        .map(|k| {
            let parts: Vec<f64> = terms.iter().map(|(lu, r)| lu + r.log_sums[ti][k]).collect();
            numerics::log_sum_exp(&parts) - mass.ln()
        })
        .collect()
}

/// The text of one finished run, as `gen/measure.py` reads it: per policy,
/// its status and, on success, a line per draw and a line per stop after the
/// training extent. Numbers are written in the shortest form that reads back
/// to the same `f64`.
fn run_text(job: &str, training_extent: f64, runs: &[(&str, Result<Prediction, String>)]) -> String {
    let join = |v: &[f64]| v.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(",");
    let na = |x: Option<f64>| x.map_or("NA".to_string(), |v| format!("{v}"));
    let mut out = format!("job\t{job}\n");
    for (name, run) in runs {
        let p = match run {
            Err(refusal) => {
                out.push_str(&format!("{name}\tfailed\t{}\n", refusal.replace(['\t', '\n'], " ")));
                continue;
            }
            Ok(p) => p,
        };
        out.push_str(&format!("{name}\tok\n"));
        for (m, (inc, z)) in p.increments.iter().zip(&p.zero_at).enumerate() {
            let z = z.map_or("NA".to_string(), |c| format!("{}", p.obs_times[c]));
            out.push_str(&format!("{name}\tdraw\t{m}\t{z}\t{}\n", join(inc)));
        }
        for (s, &t) in p.stops.iter().zip(&p.obs_times) {
            if t <= training_extent + sim::time::TIME_TIE_EPS {
                continue;
            }
            let none = "NA\tNA\tNA\tNA\tNA\tNA\t0".to_string();
            let (kind, diag, weights) = match &s.weights {
                WeightsAt::Reweighted(iw) => {
                    let d = iw.diagnostics();
                    let reliability = match d.reliability() {
                        score::importance::Reliability::Reliable => "reliable".to_string(),
                        score::importance::Reliability::Unreliable(why) => {
                            why.iter().map(|w| format!("{w:?}")).collect::<Vec<_>>().join("+")
                        }
                    };
                    let diag = format!(
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        na(d.khat()),
                        d.threshold(),
                        d.kish_ess(),
                        na(d.r_eff()),
                        na(d.psis_ess()),
                        reliability,
                        d.n_zero_ratio()
                    );
                    ("reweighted", diag, join(iw.weights()))
                }
                WeightsAt::Equal => ("equal", none, "NA".to_string()),
                WeightsAt::Fixed => ("fixed", none, "NA".to_string()),
                WeightsAt::Point => ("point", none, "NA".to_string()),
            };
            out.push_str(&format!(
                "{name}\tstop\t{t}\t{kind}\t{diag}\t{}\t{}\t{}\t{}\t{}\t{weights}\n",
                s.observed.given_survival,
                s.survival.surviving_mass,
                s.survival.n_live,
                join(&s.band),
                join(&s.log_predictive),
            ));
        }
    }
    out
}

/// The oracle's directory, and the directory of the measurement's runs that
/// `make reweighting-measure-runs` writes the jobs file into.
const ORACLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../tests/external/reweighting_oracle");
const RUNS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/reweighting-runs");

/// The measurement's runs: each job of `RUNS/jobs.tsv` whose result is not
/// yet in `RUNS`, predicted under both policies and written to
/// `RUNS/<job>.tsv`. `make reweighting-measure-runs` writes the jobs file,
/// whose `# harness` line gives the training extent and the number of
/// counts, and starts several of these processes at once: each takes a job
/// by creating its `<job>.claim` file, which fails when another process has,
/// so a stopped run resumes from the files already written once the target
/// has removed the claims of the processes it stopped.
#[test]
#[ignore = "the reweighting measurement's runs, started by `make reweighting-measure-runs`"]
fn reweighting_measurement_runs() {
    let oracle = std::path::Path::new(ORACLE);
    let out = std::path::Path::new(RUNS);
    let (model, _) =
        crate::util::load_model(oracle.join("models/sir20.camdl").to_str().unwrap(), crate::util::CompileSettings::default()).unwrap();
    let fixed: Vec<(String, f64)> = toml::from_str::<toml::Table>(&std::fs::read_to_string(oracle.join("params/fixed.toml")).unwrap())
        .unwrap()
        .into_iter()
        .map(|(k, v)| (k, v.as_float().or_else(|| v.as_integer().map(|i| i as f64)).expect("a fixed value is a number")))
        .collect();
    let jobs = std::fs::read_to_string(out.join("jobs.tsv")).unwrap();
    let header = jobs.lines().find_map(|l| l.strip_prefix("# harness\t")).expect("the jobs file's `# harness` line");
    let [training_extent, support] = header.split('\t').collect::<Vec<_>>()[..] else { panic!("`# harness\t{header}`") };
    let (training_extent, support): (f64, usize) = (training_extent.parse().unwrap(), support.parse().unwrap());
    for line in jobs.lines().filter(|l| !l.starts_with('#') && !l.starts_with("job\t")) {
        let [job, data, particles, seed, values] = line.split('\t').collect::<Vec<_>>()[..] else { panic!("job line `{line}`") };
        let file = out.join(format!("{job}.tsv"));
        if file.exists() {
            continue;
        }
        let claim = out.join(format!("{job}.claim"));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&claim) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!("{}: {e}", claim.display()),
        }
        let values: Vec<f64> = values.split(',').map(|v| v.parse().unwrap()).collect();
        let harness =
            Harness::new(&model, &fixed, "beta", values[0], data, training_extent, support, sim::rng::BinomialAlgorithm::default())
                .unwrap();
        let chains = vec![None; values.len()];
        let (particles, seed): (usize, u64) = (particles.parse().unwrap(), seed.parse().unwrap());
        let runs: Vec<(&str, Result<Prediction, String>)> = [("E4", ParameterUpdate::ImportanceReweight), ("E4_0", ParameterUpdate::Fixed)]
            .into_iter()
            .map(|(name, policy)| {
                let p = harness.predict(&values, &chains, particles, seed, policy).unwrap_or_else(|defect| panic!("{job}: {defect}"));
                (name, p)
            })
            .collect();
        let tmp = file.with_extension("tmp");
        std::fs::write(&tmp, run_text(job, training_extent, &runs)).unwrap();
        std::fs::rename(&tmp, &file).unwrap();
        std::fs::remove_file(&claim).unwrap();
    }
}
