//! The PGAS state-source measurement's access to the forecast driver
//! (`tests/external/reweighting_oracle/gen/state_source.py`,
//! `docs/dev/notes/2026-11-29-pgas-state-source-measurement.md`).
//!
//! The measurement scores each forecast by the whole distribution of every
//! target's count, so it needs every draw the forecast makes, of which
//! `forecast-samples.tsv` keeps five per posterior draw. This module runs what
//! `camdl predict --horizon` runs for one stored PGAS fit: the forecast plan
//! from the end of the training rows, the draws of the fit's `draws.tsv`
//! subsampled by [`PosteriorDraws::subsample`], [`OriginEnsemble::from_fit`]
//! over the fit's restart states, and [`fixed_origin_forecast`]; and it
//! times the driver call. For the exact reference it writes the oracle's
//! pairs (β, S, I) as a restart-state file and reads them back through the
//! same constructor, so the exact draws run through the same restart path.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use crate::fit::forecast_driver::{extend_run, fixed_origin_forecast, DriverConfig, HeldOutValues, OriginInputs};
use crate::fit::forecast_plan::{DesignInput, ForecastPlan, PlanStream};
use crate::fit::origin_ensemble::{Expected, OriginEnsemble};
use crate::fit::predict::{ConvergenceStatus, DrawKeys, PosteriorDraws};
use crate::fit::restart_states::RestartLayout;
use crate::fit::training_partition::{TrainingPartition, WholeFiles};
use sim::inference::restart::{OpenBin, RestartState};

/// The oracle's directory, and the directory of the measurement's runs.
const ORACLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../tests/external/reweighting_oracle");
const RUNS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/state-source-runs");

/// One forecast's draws: per target week, how many draws gave each count.
struct Counts {
    seconds: f64,
    weeks: Vec<(f64, Vec<u64>)>,
}

/// The model, its training rows and the forecast plan of one data set.
struct Problem {
    model: ir::Model,
    compiled: Arc<sim::CompiledModel>,
    streams: Vec<crate::fit::runner::ObsStream>,
    plan: ForecastPlan,
    extended: Arc<sim::CompiledModel>,
    /// The structural hash of the model as compiled, before the harness sets
    /// its parameter values: the hash the fit wrote in its restart states.
    hash: String,
}

fn problem(model: &ir::Model, hash: &str, training: &Path, reach: f64) -> Problem {
    let compiled = Arc::new(sim::CompiledModel::new(model.clone()).unwrap());
    let opts = crate::caltime_load::TimeOpts {
        origin: None, time_unit: &model.time_unit, dt: 1.0, t_start: model.simulation.t_start,
        format: crate::caltime_load::TimeFormat::Auto,
    };
    let effective: indexmap::IndexMap<String, String> =
        [("cases".to_string(), training.to_string_lossy().into_owned())].into_iter().collect();
    let streams = crate::fit::runner::resolve_and_load_obs_streams(model, &compiled, &effective, &opts).unwrap();
    let rows: BTreeMap<String, Vec<crate::fit::observed_rows::ObservedRow>> =
        streams.iter().map(|s| (s.name.clone(), s.rows.clone())).collect();
    let partition = TrainingPartition::whole(&rows, WholeFiles::NoHoldout).unwrap();
    let conditioning = crate::fit::conditioning_rows::ConditioningRows::new(&partition, &rows, rows.clone()).unwrap();
    let boundaries = crate::fit::observation_boundaries::ObservationBoundaries::new(
        model.simulation.t_start, streams.iter().flat_map(|s| &s.rows));
    let plan_streams: Vec<PlanStream> = model.observations.iter()
        .map(|o| PlanStream { obs: o, held_out: &[], design: DesignInput::NotSupplied })
        .collect();
    let origin = partition.extent();
    let plan = ForecastPlan::new(partition, conditioning, origin, &boundaries, reach, &plan_streams).unwrap();
    let mut m = model.clone();
    extend_run(&mut m, &plan);
    let extended = Arc::new(sim::CompiledModel::new(m).unwrap());
    Problem { model: model.clone(), compiled, streams, plan, extended, hash: hash.to_string() }
}

/// The posterior of a stored fit's `draws.tsv`, keyed for its restart states.
fn posterior_of(run: &Path) -> PosteriorDraws {
    let text = std::fs::read_to_string(run.join("draws.tsv")).unwrap();
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let (mut draws, mut keys) = (Vec::new(), Vec::new());
    for l in lines {
        let c: Vec<&str> = l.split('\t').collect();
        keys.push(Some((c[0].parse().unwrap(), c[1].parse().unwrap())));
        draws.push(head[2..].iter().zip(&c[2..]).map(|(n, v)| (n.to_string(), v.parse::<f64>().unwrap())).collect());
    }
    let rows = (0..keys.len()).collect();
    PosteriorDraws::new(draws, "pgas".into(), Some(crate::run_meta::FitAlgorithm::Pgas),
        crate::args::types::ForwardBackend::ChainBinomial, ConvergenceStatus::NotAssessed)
        .unwrap()
        .with_keys(DrawKeys { method_dir: run.to_path_buf(), per_draw: keys, rows })
        .unwrap()
}

/// The exact pairs of `pairs` as a fit's restart states at `origin` in a
/// directory of their own, and the posterior of their β.
fn exact_posterior(p: &Problem, pairs: &Path, dir: &Path) -> PosteriorDraws {
    let text = std::fs::read_to_string(pairs).unwrap();
    let layout = RestartLayout {
        params: vec!["beta".into()],
        compartments: vec!["S".into(), "I".into(), "R".into()],
        slots: vec!["cases".into()],
    };
    let n0 = 20;
    let origin = p.plan.origin();
    let mut out = layout.header(&p.hash, p.model.simulation.t_start);
    let mut draws = Vec::new();
    for (m, l) in text.lines().skip(1).enumerate() {
        let c: Vec<&str> = l.split('\t').collect();
        let (beta, s, i): (f64, i64, i64) = (c[0].parse().unwrap(), c[1].parse().unwrap(), c[2].parse().unwrap());
        // The fit's bin at day 42 holds week 6's infections, opened at 35;
        // the forecast's model resets it at 42, where its first target opens.
        let st = RestartState {
            t: origin, counts: vec![s, i, n0 - s - i],
            bins: vec![OpenBin { slot: "cases".into(), opened_at: origin - 7.0, count: 0 }],
        };
        out += &layout.row(0, m, &[beta], &st).unwrap();
        draws.push(indexmap::IndexMap::from([("beta".to_string(), beta)]));
    }
    std::fs::create_dir_all(dir.join("chain_0")).unwrap();
    std::fs::write(dir.join("chain_0/restart_states.tsv"), out).unwrap();
    let n = draws.len();
    PosteriorDraws::new(draws, "exact".into(), Some(crate::run_meta::FitAlgorithm::Pgas),
        crate::args::types::ForwardBackend::ChainBinomial, ConvergenceStatus::NotAssessed)
        .unwrap()
        .with_keys(DrawKeys { method_dir: dir.to_path_buf(), per_draw: (0..n).map(|m| Some((0, m))).collect(), rows: (0..n).collect() })
        .unwrap()
}

/// The forecast of `p` from `posterior`'s `draws` draws, from the stored
/// states (`fit`) with `per_draw` replicates or from a filter per draw
/// (`filter`) of `per_draw` particles.
fn forecast(p: &Problem, posterior: &PosteriorDraws, fit: bool, draws: usize, per_draw: usize, seed: u64, support: usize)
    -> Result<Counts, String>
{
    let idx = posterior.subsample(draws);
    let params: Vec<Vec<f64>> = idx.iter().map(|&i| {
        let mut v = p.extended.default_params.clone();
        for (n, x) in &posterior.draws()[i] {
            if let Some(&k) = p.extended.param_index.get(n.as_str()) {
                v[k] = *x;
            }
        }
        v
    }).collect();
    let ensemble = match fit {
        true => Some(OriginEnsemble::from_fit(posterior, &idx, &Expected {
            origin: p.plan.origin(),
            model_hash: &p.hash,
            t_start: p.model.simulation.t_start,
            compartments: p.compiled.int_local_to_global.len(),
        })?),
        false => None,
    };
    let inputs = match &ensemble {
        Some(e) => OriginInputs::Fit { param_sets: &params, ensemble: e },
        None => OriginInputs::Filter { param_sets: &params },
    };
    let config = DriverConfig {
        n_particles: per_draw, dt: 1.0, base_seed: seed, record_expected: false, trace_pre_origin: false,
        binomial: sim::rng::BinomialAlgorithm::default(), training_extent: p.plan.origin(), reweight: false,
    };
    let start = std::time::Instant::now();
    let fc = fixed_origin_forecast(p.plan.clone(), &p.streams, &HeldOutValues::none(&p.plan), p.extended.clone(), inputs, config)
        .map_err(|f| f.describe(|d| format!("draw {d}")))?;
    let seconds = start.elapsed().as_secs_f64();
    let weeks = p.plan.targets().iter().zip(&fc.draws).map(|(t, ys)| {
        let mut c = vec![0u64; support];
        for &y in ys {
            c[y as usize] += 1;
        }
        (t.measures.end(), c)
    }).collect();
    Ok(Counts { seconds, weeks })
}

/// The run directory of the one fit stored under `store`.
fn run_dir(store: &Path) -> std::path::PathBuf {
    let mut stack = vec![store.to_path_buf()];
    while let Some(d) = stack.pop() {
        if d.join("draws.tsv").is_file() && d.join("pgas_summary.json").is_file() {
            return d;
        }
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            if e.path().is_dir() {
                stack.push(e.path());
            }
        }
    }
    panic!("no PGAS run under {}", store.display())
}

/// The measurement's forecasts: each job of `RUNS/jobs.tsv` whose result is
/// not yet in `RUNS/results`, written there as `<job>.tsv`. `make
/// state-source-measure-runs` writes the jobs file and the fits it names,
/// then starts several of these processes; each takes a job by creating its
/// `<job>.claim` file, which fails when another process has, so a stopped run
/// resumes from the files already written once the target has removed the
/// claims of the processes it stopped.
#[test]
#[ignore = "the PGAS state-source measurement's forecasts, started by `make state-source-measure-runs`"]
fn state_source_measurement_runs() {
    let runs = Path::new(RUNS);
    let results = runs.join("results");
    std::fs::create_dir_all(&results).unwrap();
    let oracle = Path::new(ORACLE);
    let (mut model, _) =
        crate::util::load_model(oracle.join("models/sir20.camdl").to_str().unwrap(), crate::util::CompileSettings::default()).unwrap();
    let hash = ir::model_hash::model_ir_hash(&model).to_hex();
    let fixed: toml::Table = toml::from_str(&std::fs::read_to_string(oracle.join("params/fixed.toml")).unwrap()).unwrap();
    for p in &mut model.parameters {
        if let Some(v) = fixed.get(&p.name) {
            p.value = p.value.with_value(v.as_float().or_else(|| v.as_integer().map(|i| i as f64)).unwrap());
        }
        if p.name == "beta" {
            p.value = p.value.with_value(0.1);
        }
    }
    let jobs = std::fs::read_to_string(runs.join("jobs.tsv")).unwrap();
    let header = jobs.lines().find_map(|l| l.strip_prefix("# harness\t")).expect("the jobs file's `# harness` line");
    let [_origin, support, reach] = header.split('\t').collect::<Vec<_>>()[..] else { panic!("`# harness\t{header}`") };
    let (support, reach): (usize, f64) = (support.parse().unwrap(), reach.parse().unwrap());
    let mut problems: BTreeMap<String, Problem> = BTreeMap::new();
    let mut fits: BTreeMap<String, PosteriorDraws> = BTreeMap::new();
    for line in jobs.lines().filter(|l| !l.starts_with('#') && !l.starts_with("job\t")) {
        let [job, kind, training, source, draws, per_draw, seed] = line.split('\t').collect::<Vec<_>>()[..] else {
            panic!("job line `{line}`")
        };
        let file = results.join(format!("{job}.tsv"));
        if file.exists() {
            continue;
        }
        let claim = results.join(format!("{job}.claim"));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&claim) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!("{}: {e}", claim.display()),
        }
        let p = problems.entry(training.to_string()).or_insert_with(|| problem(&model, &hash, Path::new(training), reach));
        let (draws, per_draw, seed): (usize, usize, u64) = (draws.parse().unwrap(), per_draw.parse().unwrap(), seed.parse().unwrap());
        let result = match kind {
            "fit" | "filter" => {
                let posterior = fits.entry(source.to_string())
                    .or_insert_with(|| posterior_of(&run_dir(&Path::new(source).join("store"))));
                forecast(p, posterior, kind == "fit", draws, per_draw, seed, support)
            }
            "exact" => {
                let dir = results.join(format!("{job}.states"));
                let posterior = exact_posterior(p, Path::new(source), &dir);
                let r = forecast(p, &posterior, true, draws, per_draw, seed, support);
                std::fs::remove_dir_all(&dir).unwrap();
                r
            }
            other => panic!("job kind `{other}`"),
        };
        let mut out = format!("job\t{job}\n");
        match result {
            Ok(c) => {
                out += &format!("status\tok\nseconds\t{}\n", c.seconds);
                for (w, (end, counts)) in c.weeks.iter().enumerate() {
                    let _ = end;
                    out += &format!("week\t{}\t{}\n", 7 + w,
                        counts.iter().map(u64::to_string).collect::<Vec<_>>().join(","));
                }
            }
            Err(why) => out += &format!("status\tfailed\t{}\n", why.replace(['\t', '\n'], " ")),
        }
        let tmp = file.with_extension("tmp");
        std::fs::write(&tmp, out).unwrap();
        std::fs::rename(&tmp, &file).unwrap();
        std::fs::remove_file(&claim).unwrap();
    }
}

/// The cost of one restart-state replay on the spatial polio fixture
/// (`tests/fixtures/polio_afp_es/`), the largest PGAS model in the
/// repository: a reference path at the truth over its whole observation
/// axis, replayed by [`RestartState::at_end_of`] as the PGAS save callback
/// replays every retained draw. Writes the mean seconds per replay, the
/// substeps and the interval slots to `RUNS/replay_cost.tsv`; the note sets
/// it beside the fit's seconds per sweep.
#[test]
#[ignore = "a timing of the restart-state replay, reported in docs/dev/notes/2026-11-29-pgas-state-source-measurement.md"]
fn restart_replay_cost() {
    let dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../tests/fixtures"));
    let (mut model, _) = crate::util::load_model(dir.join("polio_afp_es_2patch.camdl").to_str().unwrap(),
        crate::util::CompileSettings::default()).unwrap();
    let truth: toml::Table = toml::from_str(&std::fs::read_to_string(dir.join("polio_afp_es_2patch.params.toml")).unwrap()).unwrap();
    for p in &mut model.parameters {
        if let Some(v) = truth.get(&p.name) {
            p.value = p.value.with_value(v.as_float().or_else(|| v.as_integer().map(|i| i as f64)).unwrap());
        }
    }
    let compiled = Arc::new(sim::CompiledModel::new(model.clone()).unwrap());
    let dt = 1.0;
    let opts = crate::caltime_load::TimeOpts {
        origin: None, time_unit: &model.time_unit, dt, t_start: model.simulation.t_start,
        format: crate::caltime_load::TimeFormat::Auto,
    };
    let data = dir.join("polio_afp_es/data");
    let effective: indexmap::IndexMap<String, String> = [("afp", "afp.tsv"), ("es", "es.tsv")].iter()
        .map(|(s, f)| (s.to_string(), data.join(f).to_string_lossy().into_owned())).collect();
    let streams = crate::fit::runner::resolve_and_load_obs_streams(&model, &compiled, &effective, &opts).unwrap();
    let specs = crate::fit::runner::stream_specs_from_obs_streams(&streams);
    let (bound, _) = sim::inference::BoundObs::bind(model.simulation.t_start, specs).unwrap();
    let obs = sim::inference::MultiStreamObsModel::new(bound, compiled.clone()).unwrap();
    let observations: Vec<sim::inference::particle_filter::Observation> = obs.obs_times().iter()
        .map(|&t| sim::inference::particle_filter::Observation { time: t, value: 0.0 }).collect();
    let map = sim::inference::pgas::build_obs_at_substep(&observations, model.simulation.t_start, dt).unwrap();
    let end = *obs.obs_times().last().unwrap();
    let mut rng = sim::rng::StatefulRng::new(7);
    let path = sim::inference::pgas::simulate_reference(&compiled, &compiled.default_params, end, dt, &mut rng).unwrap();
    let n = 200;
    let start = std::time::Instant::now();
    let mut opened = 0.0;
    for _ in 0..n {
        let r = RestartState::at_end_of(&path, &obs, &map, model.simulation.t_start).unwrap();
        opened += r.bins.iter().map(|b| b.opened_at).sum::<f64>();
    }
    let per = start.elapsed().as_secs_f64() / n as f64;
    let text = format!("seconds_per_replay\t{per}\nsubsteps\t{}\nslots\t{}\ncompartments\t{}\nstops\t{}\nchecksum\t{opened}\n",
        path.substeps.len(), obs.n_interval_streams(), compiled.int_local_to_global.len(), obs.obs_times().len());
    std::fs::create_dir_all(RUNS).unwrap();
    std::fs::write(Path::new(RUNS).join("replay_cost.tsv"), text).unwrap();
}
