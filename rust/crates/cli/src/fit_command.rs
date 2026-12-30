//! `camdl fit run` on the run store (`docs/dev/proposals/2026-11-20-run-store-api.md`,
//! "Worked example: `camdl fit run`").
//!
//! ```text
//! FitRunInvocation ──split──► declared │ execution │ request │ given
//!        declared ──run_config::resolve──► ResolvedFitConfig
//!                                            │
//!     per dataset × sweep point: resolve_problem ──► FitProblem (atomic, written once)
//!                                            │
//!                  per seed: FitRunIdentity ──► FitRun (in place, under `runs/`)
//!                                            │
//!          fit::run_method writing into the run's folder as it runs
//! ```
//!
//! A fit is a problem and the runs on it. The problem holds the training rows
//! of each bound data file, the held-out rows' dates, the tables, the
//! estimated set and the settings; it is stored once and every method run on
//! it shares it. Each run holds the method's settings with each estimated
//! parameter's resolved step (`fit::steps`), the `start`s, its seed,
//! where its chains start, and its length; a resume is a new run with a longer
//! length whose identity holds a dependency on the base's carried chain files.
//!
//! A fit run is written in place: the method opens each of its files in the
//! run (`fit::output::LiveRun`) and writes it in the run's folder as it
//! runs, so a reader of the store sees a chain's trace grow. Its progress
//! snapshot and each line of its event log go to the run's own progress and
//! event records. When the method ends, the run declares the files its
//! outcome calls for and is finished. A failure the run's identity determines
//! is not distinguished from one a rerun could change: a method that stops
//! with an error leaves the run's folder marked failed with the reason, and
//! the next run of the command computes it again.

// The store's error carries the paths and owners a person acts on, and is
// returned once per result.
#![allow(clippy::result_large_err)]

use std::path::Path;
use std::sync::Arc;

use store::{Begin, ContentAddressed, Identity, Reuse, Stored};

use crate::camdl_store::{CompiledModel, ProcessSeed};
use crate::fit::config_v2::{self, Algorithm};
use crate::fit_store::{
    ChainIdentity, FitProblem, FitRun, FitRunIdentity, MethodIdentity, ModelSourceFile, ProblemAttributes,
    RunAttributes, StartInput, StartSource,
};
use crate::out::Out;
use crate::result_files::fit_run::PlannedMethod;

/// The files a resume carries from its base, per chain.
const CARRIED: [&str; 3] = crate::fit::resumed_chain::CARRIED_CHAIN_FILES;

/// `camdl fit run`: its inputs split by class, the configuration resolved from
/// the declared inputs, and the problems and runs it names computed on the
/// run store.
pub(crate) fn cmd_fit_run(inv: crate::args::FitRunInvocation) {
    let out = Out::new(false);
    let _eval_stats_guard = crate::util::EvalStatsReportGuard::start();
    let (declared, execution, exports, request, given) = store::Inputs::split(inv).into_parts();
    let (exports,) = exports.into_parts();
    let (_problem_exports, (), (), manifest, link_root) = exports.into_parts();
    let (declared, no_licm) = declared.into_parts();
    let (config, problem, run, method) = declared.into_parts();
    let (forcing_extrapolation, emit_every, dt, sweep) = problem.into_parts();
    let (allow_forcing_extrapolation,) = forcing_extrapolation.into_parts();
    let (seed, starts_seed, starts, starts_chains, starts_top, starts_jitter, starts_distinct_origins, resume) = run.into_parts();
    let (
        decibans_thresh,
        no_dt_check,
        dt_check_strict,
        binomial,
        dt_check_halvings,
        cooling_target_iters,
        max_tree_depth,
        trajectory_warmup,
        csmc_sweeps_per_nuts,
        n_trajectories,
        diagonal_mass,
        no_nuts,
        no_ancestor_sampling,
        no_adapt,
        adapt_start,
        reparameterization,
        no_reparameterizations,
    ) = method.into_parts();
    let crate::args::FitRunInvocationExecution { args: run_execution, no_ir_cache } = &execution;
    let compile = crate::util::CompileSettings::resolve(no_licm, *no_ir_cache);
    let (request,) = request.into_parts();
    let (_problem_request, _run_request, _method_request, force, label, store_flag) = request.into_parts();

    // The resolution reads the arguments reassembled, every declared input
    // placed back in the struct it reads.
    let a = crate::args::FitRunArgs {
        config: config.clone(),
        problem: crate::args::FitProblemFlags {
            forcing_extrapolation: crate::args::ForcingExtrapolationArg { allow_forcing_extrapolation },
            emit_every,
            dt,
            sweep,
        },
        run: crate::args::FitRunFlags {
            seed,
            starts_seed,
            starts,
            starts_chains,
            starts_top,
            starts_jitter,
            starts_distinct_origins,
            resume,
        },
        method: crate::args::FitMethodFlags {
            decibans_thresh,
            no_dt_check,
            dt_check_strict,
            binomial,
            dt_check_halvings,
            cooling_target_iters,
            max_tree_depth,
            trajectory_warmup,
            csmc_sweeps_per_nuts,
            n_trajectories,
            diagonal_mass,
            no_nuts,
            no_ancestor_sampling,
            no_adapt,
            adapt_start,
            reparameterization,
            no_reparameterizations,
        },
        allow_nonconverged_source: run_execution.allow_nonconverged_source,
        parallel: run_execution.parallel,
        force,
        label: label.clone(),
        manifest: manifest.clone(),
        link_root: link_root.clone(),
        store: None,
    };
    let link_root = crate::link_tree::link_root(link_root.as_deref());
    let bindings = crate::bindings::claim(&out, manifest.as_deref(), link_root, label.as_deref());

    // A fit nests Rayon parallelism (chains × particle filter) on the global
    // pool; `--parallel` / CAMDL_PARALLEL caps it (0 = all cores).
    if a.parallel > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(a.parallel).build_global();
    }
    log::debug!("fit run: running on {} threads", rayon::current_num_threads());

    // The fit file, read once: the text every step parses and what each run
    // keeps as its `fit.toml`.
    let source = store::SourceBytes::read(&config)
        .unwrap_or_else(|e| out.fail(format!("error: cannot read {}: {e}", config.display())));
    let text = String::from_utf8(source.bytes().to_vec())
        .unwrap_or_else(|e| out.fail(format!("error: {}: {e}", config.display())));
    let (resolved, _forcing_route) = crate::fit::run_config::resolve(&a, text, compile, &out);
    refuse_before_storing(&out, &resolved, &config.to_string_lossy());

    let request = crate::camdl_store::store_request_with_fit_file(label, force, store_flag, resolved.store_root.clone())
        .unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let store = crate::camdl_store::open(&request).unwrap_or_else(|e| {
        out.fail(format!("error: the run store at {}: {e}", crate::camdl_store::root_of(&request).display()))
    });
    let given = given.with_file("config", store::Given::default(), &source);
    let info = store::RunInfo::new(&given, &execution, &request).unwrap_or_else(|e| out.fail(format!("error: {e}")));

    let fit_path = config.to_string_lossy().into_owned();
    let failures = run_fit(out, FitCommand { fit_path, source, resolved, store: &store, info: &info, reuse: request.reuse() });
    let out = Out::new(false);
    let invocation = info.finish(&store).unwrap_or_else(|e| out.fail(format!("error: recording the invocation: {e}")));
    if let (Some(label), Some(before)) = (invocation.label(), invocation.took_label_from()) {
        out.say(format_args!("note: @{label} now names run(s) of invocation {}, which took it from invocation {before}",
            invocation.seq()));
    }
    if !failures.is_empty() {
        out.fail(format!("error: {} of this invocation's problems and runs did not complete:\n  {}",
            failures.len(), failures.join("\n  ")));
    }
    crate::bindings::write(&out, &bindings, &store, &invocation);
}

/// What one `fit run` computes with, past its resolution.
struct FitCommand<'a> {
    /// The fit file as typed.
    fit_path: String,
    /// Its bytes, as read: what each run keeps as its `fit.toml`.
    source: store::SourceBytes,
    resolved: crate::fit::run_config::ResolvedFitConfig,
    store: &'a store::Store,
    info: &'a store::RunInfo,
    reuse: Reuse,
}

/// One problem of the invocation: a dataset (the file's data, or one
/// generated by `[synthetic]`) at one sweep point.
struct ProblemCell {
    /// The problem the methods run on, the sweep point's values in `[fixed]`.
    problem: config_v2::Problem,
    sweep_point: Vec<(String, f64)>,
    dataset: Option<usize>,
}

/// Refuses, before the store is opened, what the fit file and the flags ask
/// that cannot run: a sweep over a parameter in `[estimate]` or not in
/// `[fixed]`, and a
/// scenario that sets a parameter `[estimate]`, `[fixed]` or the sweep also
/// sets. A refused run leaves nothing behind.
fn refuse_before_storing(out: &Out, resolved: &crate::fit::run_config::ResolvedFitConfig, fit_path: &str) {
    let config = &resolved.config;
    let model = &resolved.model;
    let sweep_specs = &resolved.sweep;
    // ── Validate sweeps ───────────────────────────────────────────────────
    let fixed_resolved = config.problem.fixed.resolve().unwrap_or_default();
    for (name, _) in sweep_specs.iter() {
        if config.problem.estimate.contains_key(name) {
            out.fail(format!("error: cannot sweep '{name}' — it is in [estimate].\n  \
                       Sweeps override [fixed] parameters. Move '{name}' to [fixed] first."));
        }
        if !fixed_resolved.contains_key(name) {
            out.fail(format!("error: sweep parameter '{}' not found in [fixed].\n  \
                       Available fixed params: {}",
                name, fixed_resolved.keys().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")));
        }
    }

    // ── Refuse a scenario that disagrees with [estimate], [fixed] or the sweep
    // The resolver puts the scenario above both [fixed] and a sweep point
    // (`docs/camdl-run-spec.md` §1.3); on the same parameter that would
    // silently discard what the user wrote.
    if let Some(scenario) = config.problem.scenario.as_deref() {
        let mut refusals: Vec<String> = Vec::new();
        let estimated: Vec<&str> = config.problem.estimate.keys().map(|k| k.as_str()).collect();
        refusals.extend(crate::params_resolver::scenario_estimate_collision(
            model, scenario, &estimated, crate::params_resolver::EstimatedBy::FitToml(fit_path),
        ).unwrap_or_else(|e| out.fail(format!("error: {e}"))));
        refusals.extend(crate::params_resolver::scenario_fixed_collision(
            model, scenario, &fixed_resolved, fit_path,
        ).unwrap_or_else(|e| out.fail(format!("error: {e}"))));
        if !sweep_specs.is_empty() {
            let varied = crate::params_resolver::coordinate_values(
                sweep_specs.iter().flat_map(|(k, vs)| vs.iter().map(move |v| (k.as_str(), *v))),
            );
            refusals.extend(crate::params_resolver::scenario_coordinate_collision(
                model,
                &crate::sim_job::ScenarioRef::Named(scenario.to_string()),
                crate::params_resolver::UserCoordinate::Sweep,
                &varied,
            ).unwrap_or_else(|e| out.fail(format!("error: {e}"))));
        }
        if !refusals.is_empty() {
            out.fail(format!("error: {}", refusals.join("\n\nerror: ")));
        }
    }

}

/// Runs the fit `cx.resolved` describes: each problem stored once, each run on
/// it computed or reused. Returns one line per problem or run that did not
/// complete.
#[expect(clippy::disallowed_methods, reason = "reads the model file the fit config's `[model]` names, kept as provenance, and the IR camdlc compiled from it, stored as the `CompiledModel` the problem depends on; the fit config is `config`, declared `#[input(identity)]` on `FitRunArgs`")]
fn run_fit(mut out: Out, cx: FitCommand<'_>) -> Vec<String> {
    let FitCommand { fit_path, source, resolved, store, info, reuse } = cx;
    let crate::fit::run_config::ResolvedFitConfig {
        config_text,
        config,
        model,
        tables,
        forcing,
        seeds: fit_seeds,
        sweep: sweep_specs,
        emit_every,
        resume,
        store_root: _,
        problem_ir,
        nuts_tuning_flags,
        fixed_via,
        starts: crate::fit::run_config::StartsPlan { resolution: starts_resolution, allow_nonconverged_source },
    } = resolved;
    let method: config_v2::Method = config.inference.method.clone().expect("resolved with a method");
    let method_name = method.algorithm.method_name();
    let mut failures: Vec<String> = Vec::new();

    let fixed_resolved = config.problem.fixed.resolve().unwrap_or_default();

    // The fit's partition into estimated and fixed, from its role
    // declarations; recorded in each run's `fit.meta.json`.
    let fit_roles = crate::fit::resolve_fit_roles(&config.problem, &model, fixed_via, &sweep_specs);

    // Expand the Cartesian product of the sweep points.
    let sweep_points: Vec<Vec<(String, f64)>> = {
        let mut points: Vec<Vec<(String, f64)>> = vec![vec![]];
        for (name, values) in &sweep_specs {
            points = points
                .iter()
                .flat_map(|pt| values.iter().map(move |&v| {
                    let mut p = pt.clone();
                    p.push((name.clone(), v));
                    p
                }))
                .collect();
        }
        points
    };
    let has_sweep = sweep_points.len() > 1;
    if has_sweep {
        out.say(format_args!("sweep: {} points", sweep_points.len()));
    }

    // The model's required capabilities are checked against the method's
    // declared backend before any fitting work, and the check decides which
    // kernel's band the method's acceptance diagnostics apply.
    let acceptance_kernel = crate::fit::capability_gate(&out, &method, &model, &config, &config_text,
        &nuts_tuning_flags, &fit_path);

    // Every key under `[data.observations]` / `[data.holdout]` must
    // name a declared observation source, checked before any file is read.
    if let Ok(ds) = config.problem.data_spec() {
        if let Err(e) = crate::fit::stream_bindings::StreamBindings::resolve(&model, ds) {
            out.fail(format!("error: {e}"));
        }
    }

    // ── The compiled model the problem is posed on ───────────────────────
    let model_path = config.problem.model.camdl.clone();
    let model_bytes = std::fs::read(&model_path)
        .unwrap_or_else(|e| out.fail(format!("error: cannot read the model {model_path}: {e}")));
    let model_stem = crate::hashing::path_stem_slug(&model_path).unwrap_or_else(|| "model".to_string());
    let model_source = || ModelSourceFile { bytes: model_bytes.clone(), camdl: crate::util::model_is_camdl_source(&model_path) };
    let put_model = |ir_path: &str| -> store::Dep<CompiledModel> {
        let text = std::fs::read_to_string(ir_path)
            .unwrap_or_else(|e| out.fail(format!("error: cannot read the compiled model {ir_path}: {e}")));
        let envelope = ir::envelope_from_str(&text)
            .unwrap_or_else(|e| out.fail(format!("error: IR load error from {ir_path}: {e}")));
        let parts = crate::camdl_store::CompiledParts::split(
            envelope, model_stem.clone(),
            crate::camdl_store::SourceText::read(&model_bytes, Path::new(&model_path)),
        ).unwrap_or_else(|e| out.fail(format!("error: {e}")));
        let crate::camdl_store::CompiledParts { model: part, quantities, source, attributes, provenance } = parts;
        // The quantities and contrasts do not change the fit: the model
        // source records them, and `camdl predict` evaluates those of the
        // source the run's invocation recorded.
        store::release(quantities, "the model source stores the quantities");
        crate::camdl_store::put_compiled(store, info, part, source, &attributes, &provenance)
            .unwrap_or_else(|e| out.fail(format!("error: storing the compiled model: {e}")))
    };
    let run_ir = config.problem.compiled_model().unwrap_or_else(|e| out.fail(format!("error: {e}"))).to_string();
    let (problem_model, problem_model_dep, jacobian_model): (ir::Model, store::Dep<CompiledModel>, Option<store::Dep<CompiledModel>>) =
        match &problem_ir {
            None => (model.clone(), put_model(&run_ir), None),
            Some(lean) => {
                let (lean_model, lean_json) = crate::util::load_ir(lean).unwrap_or_else(|e| out.fail(format!("error: {e}")));
                let (_, full_json) = crate::util::load_ir(&run_ir).unwrap_or_else(|e| out.fail(format!("error: {e}")));
                // The two compiles must be one model: the structural hash,
                // which ignores derivative tables and hoisting names, agrees.
                if crate::resolve::model_identity_from_ir(&lean_json) != crate::resolve::model_identity_from_ir(&full_json) {
                    out.fail("error: internal error: the compile with the state Jacobian is not the same model \
                              as the ordinary compile");
                }
                (lean_model, put_model(lean), Some(put_model(&run_ir)))
            }
        };

    // The opening block, as a record first: each run keeps it.
    let run_header = crate::fit::report::RunHeader {
        config: fit_path.to_string(),
        method: method_name.to_string(),
        model: config.problem.model.camdl.clone(),
        estimate: config.problem.estimate.keys().cloned().collect(),
        fixed: fixed_resolved.keys().cloned().collect(),
        starts: starts_resolution.describe(),
        output: crate::fit::report::display_path(store.root()),
    };
    out.say(format_args!("fit: {} (method={})", run_header.config, run_header.method));
    out.say(format_args!("  model:    {}", run_header.model));
    out.say(format_args!("  estimate: {}", run_header.estimate.join(", ")));
    out.say(format_args!("  fixed:    {}", run_header.fixed.join(", ")));
    out.say(format_args!("  starts:   {}", run_header.starts));
    out.say(format_args!("  output:   {}", run_header.output));
    crate::fit::say_ic_free(&out, &config, &model);

    // ── The problems: one per dataset and sweep point ─────────────────────
    // Generated datasets are written to a temporary directory, where the
    // problem's resolution reads them as its data files and stores their
    // training rows in the problem; nothing reads the directory afterwards.
    let synthetic_root = tempfile::Builder::new().prefix("camdl-synthetic-").tempdir()
        .unwrap_or_else(|e| out.fail(format!("error: cannot make a directory for the generated data: {e}")));
    let datasets: Vec<crate::fit::synthetic::SyntheticDataset> = match &config.problem.synthetic {
        Some(spec) if config.problem.is_synthetic_fit() => {
            let dir = synthetic_root.path().join("synthetic");
            let datasets = crate::fit::synthetic::generate_synthetic_datasets(
                spec,
                config.problem.compiled_model().unwrap_or_else(|e| out.fail(format!("error: {e}"))),
                &dir,
                config.problem.config.dt,
                config.problem.config.eval_settings(),
                emit_every.as_ref(),
            ).unwrap_or_else(|e| out.fail(format!("error: synthetic-data generation failed: {e}")));
            out.say(format_args!("synthetic: generated {} dataset{}; each is a problem's training rows",
                datasets.len(), if datasets.len() == 1 { "" } else { "s" }));
            datasets
        }
        _ => Vec::new(),
    };
    let mut cells: Vec<ProblemCell> = Vec::new();
    let data_problems: Vec<(Option<usize>, config_v2::Problem)> = if datasets.is_empty() {
        vec![(None, config.problem.clone())]
    } else {
        let spec = config.problem.synthetic.clone().expect("datasets are generated from a [synthetic] table");
        let seeds = spec.sim_seeds.to_vec().unwrap_or_else(|e| out.fail(format!("error: {e}")));
        datasets.iter().map(|ds| {
            let mut p = config.problem.clone();
            // The dataset's own generation: the table at its one seed.
            p.synthetic = Some(config_v2::SyntheticSpec {
                sim_seeds: config_v2::SeedsSpec::List(vec![seeds[ds.idx - 1]]),
                datasets: None,
                ..spec.clone()
            });
            p.data = Some(config_v2::DataSpec {
                file: None,
                observations: ds.files.iter().map(|(s, path)| (s.clone(), path.to_string_lossy().into_owned())).collect(),
                holdout_after: None,
                holdout: None,
                // Generated data replaces the observations only: the model's
                // external inputs stay bound to the files the config names.
                tables: config.problem.data.as_ref().map(|d| d.tables.clone()).unwrap_or_default(),
            });
            (Some(ds.idx), p)
        }).collect()
    };
    for (dataset, problem) in data_problems {
        for point in &sweep_points {
            let mut p = problem.clone();
            // The compile every method of this problem loads: the one with
            // the state Jacobian when the runs need it, else the problem's.
            p.compiled_digest = Some(jacobian_model.as_ref().unwrap_or(&problem_model_dep).digest());
            for (name, val) in point {
                p.fixed.values.insert(name.clone(), *val);
            }
            cells.push(ProblemCell { problem: p, sweep_point: point.clone(), dataset });
        }
    }
    let total_runs = cells.len() * fit_seeds.len();
    if total_runs > 1 {
        out.say(format_args!("grid: {} problem{} × {} seed{}", cells.len(), if cells.len() == 1 { "" } else { "s" },
            fit_seeds.len(), if fit_seeds.len() == 1 { "" } else { "s" }));
    }

    // ── Where the chains start ────────────────────────────────────────────
    let starts_rule = method.starts().cloned().unwrap_or_else(|e| out.fail(format!("error: {e}")));
    log::debug!("fit run: a starts source's verdict is lifted: {allow_nonconverged_source}");
    let resolved_starts = crate::fit::chain_starts::resolve_starts(&starts_rule, allow_nonconverged_source, Some(store))
        .unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let starts_source_record: serde_json::Value = match &resolved_starts.source {
        None => serde_json::Value::Null,
        Some(src) => serde_json::json!({
            "handle": starts_rule.source(),
            "chains": starts_rule.chains().map(crate::fit::starts::kept_ids),
            "run_id": src.run_id(),
        }),
    };
    if let Some(src) = &resolved_starts.source {
        match src.run_id() {
            Some(id) => out.say(format_args!("  starts source: run {} ({})", &id[..12],
                src.file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())),
            None => out.say(format_args!("  starts source: {}", src.file.display())),
        }
    }
    let start_input = resolved_starts.source.as_ref().map(|s| s.input.clone()).unwrap_or(StartInput::None);
    // Validate start boxes/scales once before building per-seed identities.
    let starts_identity_base = StartSource::of(&method, &config.problem.estimate, &model, start_input.clone())
        .unwrap_or_else(|e| out.fail(format!("error: {e}")));
    if method.starts_seed.is_some() && !starts_rule.uses_starts_seed() {
        out.say(format_args!(
            "{} starts_seed is unused under `starts = {}`, which does not draw from a starts RNG.",
            crate::out::paint::note_tag(),
            starts_rule.tag(),
        ));
    }
    // Every active variable's step for this method, once: from the
    // method's table, selected reparameterizations, and each parameter's domain,
    // which no sweep point or dataset changes. The run is keyed by it and runs with it.
    let steps = crate::fit::steps::resolve_for(&method, &config.problem, &model)
        .unwrap_or_else(|e| out.fail(format!("error: {fit_path}: {e}")));
    // Where each estimated parameter enters the model, against what the
    // method does with it: IF2's timing, and whether the method reads
    // anything the parameter changes.
    {
        use crate::fit::param_surfaces as ps;
        let classification = ps::param_surfaces(&model);
        let names: Vec<String> = config.problem.estimate.keys().cloned().collect();
        let priors = crate::fit::priors_precedence::resolve_priors_with_precedence(
            &names, &config.problem.estimate, &model);
        let classes = ps::use_classes(&classification, &priors, &model);
        match ps::refuse_for_method(&method.algorithm, &steps, &classification, &classes, &priors, &model) {
            Ok(warnings) => {
                for w in warnings {
                    out.say(format_args!("{} {w}", crate::out::paint::warning_tag()));
                }
            }
            Err(e) => out.fail(format!("error: {fit_path}: {e}")),
        }
    }
    let starts_ext: Option<String> = match &starts_identity_base.input {
        StartInput::File { file } => Some(file.ext.clone()),
        _ => None,
    };
    let run_files = PlannedMethod::of(&method.algorithm).files(chain_count(&method.algorithm), starts_ext.as_deref());
    let (method_identity, length) = MethodIdentity::of(&method, &steps, &model.reparameterizations)
        .unwrap_or_else(|e| out.fail(format!("error: {e}")));

    // ── The problems: each stored, then checked against the rows it trains on ──
    let mut posed: Vec<PosedCell<'_>> = Vec::new();
    for (cell_i, cell) in cells.iter().enumerate() {
        if has_sweep || cells.len() > 1 {
            let slug = point_slug(&cell.sweep_point);
            out.say(format_args!("\n═══ problem {}/{}{}{} ═══", cell_i + 1, cells.len(),
                cell.dataset.map(|i| format!(": ds_{i:02}")).unwrap_or_default(),
                if slug.is_empty() { String::new() } else { format!(" {slug}") }));
        }
        // Refuses a prior and transform whose combination would put a
        // different prior on the parameter than the one written.
        if let Err(e) = crate::fit::runner::validate_prior_transform_compat(&cell.problem.estimate, &model) {
            out.fail(format!("error: {e}"));
        }
        if let Err(e) = crate::fit::runner::validate_start_boxes(&cell.problem.estimate, &model) {
            out.fail(format!("error: {e}"));
        }
        let reads_priors = method.algorithm.requires_priors()
            || matches!(
                starts_rule,
                crate::fit::starts::ChainStarts::Spread(crate::fit::starts::Spread::FromPrior)
            );
        if reads_priors {
            for msg in crate::fit::runner::prior_truncation_warnings(&cell.problem.estimate, &model) {
                out.say(format_args!("{} {msg}", crate::out::paint::warning_tag()));
            }
        }
        let attributes = ProblemAttributes {
            model: model_stem.clone(),
            sweep_point: (!cell.sweep_point.is_empty()).then(|| point_slug(&cell.sweep_point)),
        };
        let origin = if cell.dataset.is_some() { crate::fit_store::DataOrigin::Generated } else { crate::fit_store::DataOrigin::Files };
        let posed_problem = crate::fit_store::resolve_problem(&cell.problem, &problem_model, problem_model_dep.clone(),
            model_source(), origin)
            .unwrap_or_else(|e| out.fail(format!("error: {fit_path}: {e}")));
        // The one place `fit run` says which rows train; the build is the one
        // each method's runner makes.
        let window_caps = match &method.algorithm {
            Algorithm::PMMH { .. } | Algorithm::Mh { .. } => {
                sim::inference::parameter_plan::PlanCapabilities::PMMH_OR_MH
            }
            Algorithm::PGAS { use_nuts: true, .. } => {
                sim::inference::parameter_plan::PlanCapabilities::GRADIENT_SAMPLER
            }
            Algorithm::PGAS { use_nuts: false, .. } => {
                sim::inference::parameter_plan::PlanCapabilities::PGAS_MH
            }
            _ => sim::inference::parameter_plan::PlanCapabilities::LIKELIHOOD_ONLY,
        };
        let window = crate::fit::runner::FitRunConfig::build_with_reparams(
            &cell.problem,
            Some(&method.algorithm),
            &steps,
            &method.reparameterizations,
            window_caps,
            1,
            1,
            1,
            1.0,
            1,
            fit_seeds[0],
        )
        .ok();
        if let Some(w) = &window {
            w.partition_lines.say();
            // A rate that reads a forcing past its range at every step is
            // refused here, before the problem is stored or any method runs,
            // rather than when the run ends. The filters step from the start
            // of the run to the training extent, evaluating each rate at the
            // start of a step, so the last step reads at the extent less one
            // step. What this cannot see, the engine still refuses as the run
            // meets it.
            if !forcing.allowed() {
                let t_start = w.model.simulation.t_start;
                let extent = w.training_partition.extent();
                let read = crate::forcing_extrapolation::outside_over_span(
                    &w.model, &w.compiled, t_start, extent - w.if2_config.dt);
                if let Some(o) = read.first() {
                    out.fail(crate::forcing_extrapolation::fit_span_refusal(o, t_start, extent));
                }
            }
        }
        let stored_problem: Stored<FitProblem> = match crate::camdl_store::begin::<FitProblem>(store, &posed_problem.identity, &attributes, info, Reuse::IfCompleted, crate::fit_store::problem_files(&posed_problem)) {
            Ok(Begin::Reused(stored)) => stored,
            Ok(Begin::Busy(owner)) => {
                failures.push(format!("problem {}: {}", cell_i + 1, store::Error::InProgress(owner)));
                continue;
            }
            Ok(Begin::Claimed(mut run)) => match crate::fit_store::write_problem(&mut run, &posed_problem) {
                Ok(()) => match run.finish() {
                    Ok(stored) => stored,
                    Err(e) => {
                        failures.push(format!("problem {}: {e}", cell_i + 1));
                        continue;
                    }
                },
                Err(e) => {
                    let _ = run.fail("writing the problem", &e);
                    failures.push(format!("problem {}: {e}", cell_i + 1));
                    continue;
                }
            },
            Err(e) => out.fail(format!("error: storing the problem: {e}")),
        };
        // Which rows trained, as the stored problem records it. The methods
        // run on the problem as resolved in memory, so the rows the runner's
        // build trains on must be the stored problem's.
        let partition = crate::fit_store::read_fit(store, &store::Handle::IdPrefix(stored_problem.id().key().to_hex()))
            .map(|f| f.partition)
            .unwrap_or_else(|e| out.fail(format!("error: reading the stored problem: {e}")));
        if let Some(w) = &window {
            let calendar = ir::caltime::CalendarAxis::from_model(&w.model).unwrap_or_else(|e| out.fail(format!("error: {e}")));
            let ran = w.training_partition.record(&calendar);
            if serde_json::to_value(&ran).ok() != serde_json::to_value(&partition).ok() {
                out.fail(format!(
                    "error: internal error: the rows the method trains on are not the stored problem's training \
                     rows ({:?} against {:?})",
                    ran.streams, partition.streams));
            }
        }
        // The table forcings whose values before the training extent depend
        // on rows after it: said once per problem and recorded in each run's
        // provenance. A label only; nothing it reads changes a value.
        let forcing_interpolation: Vec<crate::run_meta::ForcingInterpolationRecord> = match &window {
            Some(w) => {
                let cut = partition.extent.clone();
                let at = cut.date.clone().unwrap_or_else(|| format!("t = {}", crate::quantile::fmt_time(cut.t)));
                let found = crate::fit::forecast_covariates::fit_dependence(
                    &w.model, &w.compiled, cut.t, w.model.simulation.t_start);
                for d in &found {
                    out.say(format_args!("note: {}", d.note(&at, "the training extent")));
                }
                found.iter().map(|d| d.record(cut.clone())).collect()
            }
            None => Vec::new(),
        };
        let data_digests = crate::fit::read_data_digests(cell.problem.data_spec().unwrap_or_else(|e| out.fail(format!("error: {e}"))), &model)
            .unwrap_or_else(|e| out.fail(format!("error: {e}")))
            .with_tables(&tables);
        posed.push(PosedCell { cell_i, cell, stored_problem, partition, forcing_interpolation, data_digests });
    }

    // ── The runs: every (problem × seed) identity, declared before any is begun ──
    // A resume's base is resolved here, for every seed, so a base that does
    // not match is refused before any run is claimed.
    let mut planned: Vec<PlannedRun> = Vec::new();
    for (posed_i, p) in posed.iter().enumerate() {
        for &seed in &fit_seeds {
            let starts_for_seed = StartSource::of_with_seed(
                &method,
                &config.problem.estimate,
                &model,
                start_input.clone(),
                Some(seed),
            )
            .unwrap_or_else(|e| out.fail(format!("error: {e}")));
            let chain = ChainIdentity {
                problem: p.stored_problem.dep_all(),
                method: method_identity.clone(),
                jacobian_model: jacobian_model.clone(),
                seed: ProcessSeed { seed },
                starts: starts_for_seed,
            };
            // A resume: the base's chain identity must be this run's, and its
            // length shorter than this run's.
            let base: Option<ResumeBase> = resume.as_deref().map(|handle| {
                ResumeBase::resolve(store, handle, &chain, length, &method.algorithm)
                    .unwrap_or_else(|e| out.fail(format!("error: --resume: {e}")))
            });
            let identity = FitRunIdentity {
                chain,
                length,
                resumed_from: base.as_ref().map(|b| b.dep.clone()),
            };
            let attributes = RunAttributes { method: method_name.to_string(), seed };
            planned.push(PlannedRun { posed: posed_i, seed, identity, attributes, base });
        }
    }
    let members: Vec<(FitRunIdentity, RunAttributes, store::Wanted<FitRun>)> =
        planned.iter().map(|r| (r.identity.clone(), r.attributes.clone(), store::Wanted::none())).collect();
    let mut declared = store.declare::<FitRun>(&members, info, reuse)
        .unwrap_or_else(|e| out.fail(format!("error: declaring the runs: {e}")));

    // ── Each run, claimed only when it is computed ──────────────────────────
    let mut shown_problem: Option<usize> = None;
    for (i, r) in planned.iter().enumerate() {
        let p = &posed[r.posed];
        let seed = r.seed;
        if posed.len() > 1 && shown_problem != Some(r.posed) {
            out.say(format_args!("\n═══ runs of problem {}/{} ═══", p.cell_i + 1, cells.len()));
            shown_problem = Some(r.posed);
        }
        if fit_seeds.len() > 1 {
            out.say(format_args!("\n━━━ fit_seed={seed} ━━━"));
        }
        out.say(format_args!("\n── method: {method_name} ──"));
        let begun = declared.begin(i).unwrap_or_else(|e| out.fail(format!("error: claiming the run: {e}")));
        let mut run = match begun.map(|b| crate::camdl_store::declared(b, run_files.clone())) {
            None => {
                out.say(format_args!("  seed {seed} is listed again; its run is computed once"));
                continue;
            }
            Some(Begin::Reused(stored)) => {
                out.say(format_args!("  {}", crate::out::paint::stderr().paint(
                    &format!("cache hit — reusing {}", relative(stored.folder(), store.root())),
                    crate::out::paint::Style::Warn)));
                if let Some(note) = kept_predict_note(&stored, &config.inference.predict) {
                    out.say(format_args!("  {note}"));
                }
                continue;
            }
            Some(Begin::Busy(owner)) => {
                failures.push(format!("{method_name} seed {seed}: {}", store::Error::InProgress(owner)));
                continue;
            }
            Some(Begin::Claimed(run)) => run,
        };
        let ran = (|| -> Result<(), String> {
            let e = |e: store::Error| e.to_string();
            run.provenance_file(crate::fit_store::FIT_TOML_FILE).map_err(e)?.write_all(source.bytes()).map_err(e)?;
            crate::fit_store::write_method(&mut run, &method)
        })();
        if let Err(e) = ran {
            let _ = run.fail("writing the run's settings", &e);
            failures.push(format!("{method_name} seed {seed}: {e}"));
            continue;
        }
        let live = crate::fit::output::LiveRun::new(run);
        if let Some(b) = &r.base {
            if let Err(e) = b.carry_into(&live) {
                if let Some(run) = live.take() {
                    let _ = run.fail("carrying the base's chains", &e);
                }
                failures.push(format!("{method_name} seed {seed}: {e}"));
                continue;
            }
        }
        let resume_guard = r.identity.chain.key().to_hex();
        let finished = compute_run(&mut out, RunCompute {
            live,
            problem: &p.cell.problem,
            method: &method,
            steps: &steps,
            model: &model,
            seed,
            starts: &resolved_starts,
            base: r.base.as_ref(),
            resume_guard: &resume_guard,
            header: &run_header,
            acceptance_kernel,
            data_digests: &p.data_digests,
            input_hash: &p.stored_problem.id().key().to_hex(),
            forcing: &forcing,
            record: RunRecord {
                starts_rule: &starts_rule,
                starts_source: &starts_source_record,
                config: &config,
                config_text: &config_text,
                model: &model,
                roles: &fit_roles,
                sweep_point: &p.cell.sweep_point,
                partition: &p.partition,
                forcing_interpolation: &p.forcing_interpolation,
            },
            store_root: store.root(),
        });
        if let Err(e) = finished {
            failures.push(format!("{method_name} seed {seed}: {e}"));
        }
    }
    if cells.len() > 1 || config.problem.is_synthetic_fit() {
        out.say("note: grid summary / coverage are derived views, and `fit recovery` does not compute them yet; see https://github.com/vsbuffalo/camdl/issues/154");
    }
    failures
}

/// A problem of the fit, stored, with what each of its runs records of it.
struct PosedCell<'a> {
    cell_i: usize,
    cell: &'a ProblemCell,
    stored_problem: Stored<FitProblem>,
    partition: crate::run_meta::TrainingPartitionRecord,
    forcing_interpolation: Vec<crate::run_meta::ForcingInterpolationRecord>,
    data_digests: crate::fit::stream_bindings::BoundDataDigests,
}

/// One run the fit will compute: its problem (an index into the posed
/// problems), its seed, its identity and attributes, and the base it resumes.
struct PlannedRun {
    posed: usize,
    seed: u64,
    identity: FitRunIdentity,
    attributes: RunAttributes,
    base: Option<ResumeBase>,
}

/// `name_value__name_value`, the way a sweep point is printed and labelled.
/// The note for a reused run whose kept fit file sets `[predict]` other than
/// the file this `fit run` was given (`given`), or `None` when they agree. The
/// run's predictions take the kept file's settings, since the file given is
/// not stored with a run it did not compute.
fn kept_predict_note(stored: &store::Stored<crate::fit_store::FitRun>, given: &config_v2::PredictDefaults) -> Option<String> {
    let kept = match crate::fit_store::predict_defaults(stored) {
        Ok(kept) if kept == *given => return None,
        Ok(kept) => kept,
        Err(e) => return Some(format!("the reused run's [predict] cannot be read ({e})")),
    };
    let shown = |p: &config_v2::PredictDefaults| match p.particles {
        Some(n) => format!("particles = {n}"),
        None => "no particles".to_string(),
    };
    Some(format!(
        "this file's [predict] ({}) is not the reused run's ({}): the run keeps the fit file that computed \
         it, and its predictions default to that one's. Pass --particles to camdl predict, score or compare \
         to override it, or --force to compute the run again under this file.",
        shown(given),
        shown(&kept)
    ))
}

fn point_slug(point: &[(String, f64)]) -> String {
    point.iter().map(|(k, v)| format!("{k}_{v:.3}")).collect::<Vec<_>>().join("__")
}

/// `p` relative to `root` when it is under it.
fn relative(p: &Path, root: &Path) -> String {
    p.strip_prefix(root).unwrap_or(p).display().to_string()
}

/// The base a `--resume` continues: the stored run, the dependency this run's
/// identity holds on its carried chain files, and a scratch copy of its files
/// for the records a resume extends (its warm-up record, its lineage, its
/// segments' wall times).
struct ResumeBase {
    stored: Stored<FitRun>,
    dep: store::Dep<FitRun>,
    files: crate::fit_store::RunFiles,
    carried: Vec<String>,
}

impl ResumeBase {
    fn resolve(
        store: &store::Store,
        handle: &str,
        chain: &ChainIdentity,
        length: u64,
        algorithm: &Algorithm,
    ) -> Result<ResumeBase, String> {
        let stored = crate::fit_store::resolve_run(store, handle)?;
        let base = stored.identity();
        if base.chain.content_hash() != chain.content_hash() {
            let why = if base.chain.problem.id().key() != chain.problem.id().key() {
                "another problem, or the same problem fitted by another build of camdl"
            } else if base.chain.method.content_hash() != chain.method.content_hash() {
                "other method settings or steps"
            } else if base.chain.seed.seed != chain.seed.seed {
                "another seed"
            } else {
                "other starts or compile"
            };
            return Err(format!(
                "{handle} is not this run continued: it was fitted with {why}. A resume keeps \
                 everything but the length; run without --resume, or resume the matching run."
            ));
        }
        if !matches!(algorithm, Algorithm::PGAS { .. } | Algorithm::PMMH { .. }) {
            return Err(format!("only PGAS and PMMH runs can be resumed; this run's method is '{}'",
                algorithm.method_name()));
        }
        if length <= base.length {
            let unit = if matches!(algorithm, Algorithm::PGAS { .. }) { "sweeps" } else { "steps" };
            return Err(format!(
                "the base {handle} already holds {} {unit}, and this fit's target is {length}. A resume \
                 extends its base to a longer target; the base is itself the completed fit at its own \
                 length, and a shorter one is a fresh run without --resume.",
                base.length
            ));
        }
        let carried: Vec<String> = stored
            .result_files()
            .into_iter()
            .filter(|name| {
                let mut parts = name.splitn(2, '/');
                let (dir, file) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
                score::convergence::ChainIndex::parse_dir_name(dir).is_some() && CARRIED.contains(&file)
            })
            .map(str::to_string)
            .collect();
        if carried.is_empty() {
            return Err(format!("{handle} holds no chain state to resume from"));
        }
        let refs: Vec<&str> = carried.iter().map(String::as_str).collect();
        let dep = stored.dep_files(&refs).map_err(|e| e.to_string())?;
        let files = crate::fit_store::RunFiles::of(&stored)?;
        Ok(ResumeBase { stored, dep, files, carried })
    }

    /// Write the base's carried chain files into the run, read through the
    /// run's dependency on them. The resumed chains append to these files.
    fn carry_into(&self, live: &crate::fit::output::LiveRun) -> Result<(), String> {
        use crate::fit::output::RunWriter as _;
        for name in &self.carried {
            let bytes = live
                .with(|run| -> Result<Vec<u8>, String> {
                    let mut bytes = Vec::new();
                    std::io::Read::read_to_end(&mut run.open_in(&self.dep, name).map_err(|e| e.to_string())?, &mut bytes)
                        .map_err(|e| format!("reading the base's {name}: {e}"))?;
                    Ok(bytes)
                })
                .ok_or_else(|| "the run has already ended".to_string())??;
            live.create(name)?.write_all(&bytes)?;
        }
        Ok(())
    }
}

/// What a run keeps of how it was asked for, besides its identity.
struct RunRecord<'a> {
    starts_rule: &'a crate::fit::starts::ChainStarts,
    starts_source: &'a serde_json::Value,
    config: &'a config_v2::FitConfig,
    config_text: &'a str,
    model: &'a ir::Model,
    roles: &'a Result<crate::roles::Partition, String>,
    sweep_point: &'a [(String, f64)],
    partition: &'a crate::run_meta::TrainingPartitionRecord,
    forcing_interpolation: &'a [crate::run_meta::ForcingInterpolationRecord],
}

/// One claimed run, and what computing it needs.
struct RunCompute<'a> {
    live: Arc<crate::fit::output::LiveRun>,
    problem: &'a config_v2::Problem,
    method: &'a config_v2::Method,
    /// The method's resolved steps, which the run is keyed by.
    steps: &'a crate::fit::steps::ResolvedSteps,
    model: &'a ir::Model,
    seed: u64,
    starts: &'a crate::fit::chain_starts::ResolvedStarts,
    base: Option<&'a ResumeBase>,
    resume_guard: &'a str,
    header: &'a crate::fit::report::RunHeader,
    acceptance_kernel: Option<sim::inference::diagnostic::AcceptanceKernel>,
    data_digests: &'a crate::fit::stream_bindings::BoundDataDigests,
    input_hash: &'a str,
    forcing: &'a crate::forcing_extrapolation::ForcingPolicy,
    record: RunRecord<'a>,
    store_root: &'a Path,
}

/// Compute one claimed run: the method writing its files into the run as it
/// runs, and the run finished. A method that stops with an error ends the
/// command through `out`, which fails the run first.
fn compute_run(out: &mut Out, rc: RunCompute<'_>) -> Result<(), String> {
    let RunCompute {
        live, problem, method, steps, model, seed, starts, base, resume_guard, header, acceptance_kernel,
        data_digests, input_hash, forcing, record, store_root,
    } = rc;
    let method_name = method.algorithm.method_name();
    let run_id = live.with(|r| r.id().key().to_hex()).expect("the run is held until the method ends");
    let files: Arc<dyn crate::fit::output::RunWriter> = live.clone();
    let folder = files.folder().to_path_buf();
    // A run that fails keeps what its method wrote, in its folder, and is
    // marked failed with the reason.
    {
        let live = Arc::clone(&live);
        out.hold_failure(
            Box::new(move |operation: &str, reason: &str| match live.take() {
                Some(run) => {
                    let stray = live.stray();
                    let reason = if stray.is_empty() {
                        reason.to_string()
                    } else {
                        format!("{reason} (kept as attempt files, not files of this method: {})", stray.join(", "))
                    };
                    run.fail(operation, &reason).map_err(|e| e.to_string())
                }
                None => Ok(()),
            }),
            forcing.clone(),
            method_name,
        );
    }
    let _refusal_deferred = forcing.defer_while_claimed();

    // The declared `start`, `starts`, and `start_scale` values the starts rule
    // does not read.
    let unused_starts: Vec<String> =
        crate::fit::chain_starts::unused_written_starts(&problem.estimate, starts);
    let unused_box_priors: Vec<(String, sim::inference::pmmh::Prior)> = problem
        .estimate
        .keys()
        .map(|name| (name.clone(), crate::fit::runner::resolve_prior(name, &problem.estimate, model).0))
        .collect();
    let unused_boxes = crate::fit::chain_starts::unused_start_boxes_and_scales(
        &problem.estimate,
        starts,
        &unused_box_priors,
    );
    let mut attempt = crate::fit::execution::Execution::begin();
    attempt.write(files.as_ref()).unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let method_t0 = std::time::Instant::now();
    let progress: io::ProgressSink = {
        let live = Arc::clone(&live);
        Arc::new(move |p: &io::Progress| {
            // Best effort, like every progress write: this is a diagnostic.
            let _ = live.with(|run| run.progress(p));
        })
    };
    let heartbeat = Arc::new(crate::fit::method_heartbeat(progress, &method.algorithm));
    // The run's header names its own folder within its store, so its report
    // and its record agree, and neither depends on where the store is.
    let header = &{
        let mut h = header.clone();
        h.output = relative(&folder, store_root);
        h
    };
    let events = {
        let live = Arc::clone(&live);
        crate::out::events::EventLog::to(
            Box::new(move |v: &serde_json::Value| {
                live.with(|run| run.event(v).map_err(|e| e.to_string())).unwrap_or(Ok(()))
            }),
            "the run's event log".to_string(),
        )
    };
    let collector = out.begin_method(header.clone(), method_name, acceptance_kernel, heartbeat.clone(), Arc::clone(&files), events)
        .unwrap_or_else(|e| {
            heartbeat.failed(format!("error: {e}").as_str());
            out.fail(format!("error: {e}"))
        });

    if !matches!(method.algorithm, Algorithm::PMMH { .. }) {
        crate::fit::methods::emit_status_banner(out, method.algorithm.method_kind(), method.algorithm.backend(), None);
        if let Some(note) = crate::fit::methods::status_note(method.algorithm.method_kind(), method.algorithm.backend()) {
            out.check(crate::fit::report::Check::MethodCaveat {
                method: method_name.to_string(), note: note.to_string(), series_len: None,
            });
        }
    }
    if !unused_starts.is_empty() {
        let note = crate::fit::report::unused_starts_note(record.starts_rule.tag(), &unused_starts);
        out.say(format_args!("  {} {}", crate::out::paint::note_tag(), note));
        out.check(crate::fit::report::Check::Starts {
            mode: record.starts_rule.tag().to_string(), params: unused_starts.clone(), note,
        });
    }
    if !unused_boxes.is_empty() {
        let note = crate::fit::chain_starts::format_unused_start_boxes_note(
            record.starts_rule,
            &unused_boxes,
        );
        out.say(format_args!("  {} {}", crate::out::paint::note_tag(), note));
    }

    let ran = crate::fit::run_method(out, crate::fit::MethodContext {
        problem,
        method,
        steps,
        files: files.as_ref(),
        seed,
        starts,
        resume_base: base.map(|b| b.files.path()),
        resume_guard,
        heartbeat: &heartbeat,
        collector: &collector,
        input_hash,
    });
    if let Err(e) = out.events_result() {
        let _ = out.close_events();
        crate::fit::abandon_method(out, format!("error: {e}"));
    }
    out.method_done();

    let method_elapsed = method_t0.elapsed();
    // Each step's map and the start it is converted at, for the record.
    let step_points = crate::fit::steps::conversion_points(&problem.estimate, model)?;
    // What the run was asked to do, and what only the run can tell: its best
    // log-likelihood and chain, and for a resume, its lineage.
    let mut inputs = serde_json::json!({
        "run_id": run_id,
        "problem_id": input_hash,
        "method": method_name,
        "backend": method.algorithm.backend().as_str(),
        "seed": seed,
        "n_chains": method.algorithm.chains(),
        "algorithm": crate::fit::algorithm_record(&method.algorithm),
        "binomial": match &method.algorithm {
            Algorithm::IF2 { .. } | Algorithm::PGAS { .. } | Algorithm::PMMH { .. } =>
                serde_json::to_value(method.algorithm.binomial()).unwrap_or(serde_json::Value::Null),
            _ => serde_json::Value::Null,
        },
        "starts": record.starts_rule.spelled(),
        "chain_starts_kind": record.starts_rule.kind().as_str(),
        "starts_source": record.starts_source,
        "header": header,
        "unused_starts": { "rule": record.starts_rule.tag(), "params": unused_starts },
        "best_loglik": ran.best_loglik,
        "best_chain": ran.best_chain,
        "steps": steps.record(&step_points),
        "reparameterizations": method.reparameterizations,
    });
    if !ran.reparameterization_validation.is_empty() {
        inputs["reparameterization_validation"] =
            serde_json::to_value(&ran.reparameterization_validation)
                .unwrap_or(serde_json::Value::Null);
    }
    // The forcing override, and the forcings it held, as the record of the
    // command that ran under it.
    forcing.record_in(&mut inputs);
    if let Some(b) = base {
        let index_column = if matches!(method.algorithm, Algorithm::PGAS { .. }) { "sweep" } else { "step" };
        let parent_id = b.stored.id().key().to_hex();
        let parent_inputs = crate::fit_store::read_run_inputs(b.files.path())
            .unwrap_or_else(|e| crate::fit::abandon_method(out, format!("error: --resume lineage: {e}")));
        let lineage = crate::fit::resumed_chain::ResumeLineage::extend(
            &parent_id, &parent_inputs, index_column, &run_id, ran.resume_boundary.clone(),
        ).unwrap_or_else(|e| crate::fit::abandon_method(out, format!("error: --resume lineage: {e}")));
        attempt.earlier_segments = crate::fit::execution::Execution::segments_resuming(b.files.path(), &parent_id);
        inputs[crate::fit::resumed_chain::RESUME_KEY] = serde_json::to_value(&lineage)
            .unwrap_or_else(|e| crate::fit::abandon_method(out, format!("error: --resume lineage: {e}")));
    }
    attempt.finish(method_elapsed.as_secs_f64());
    if let Some(sampling) = out.sampling() {
        attempt.record(sampling);
    }
    attempt.write(files.as_ref()).unwrap_or_else(|e| crate::fit::abandon_method(out, format!("error: {e}")));
    let write_json = |name: &str, v: &serde_json::Value| -> Result<(), String> {
        let bytes = serde_json::to_vec_pretty(v).map_err(|e| e.to_string())?;
        files.put(name, &bytes).map_err(|e| format!("cannot write {name}: {e}"))
    };
    write_json(crate::fit_store::RUN_INPUTS_FILE, &inputs)
        .unwrap_or_else(|e| crate::fit::abandon_method(out, format!("error: {e}")));
    let sidecar = crate::fit::run_sidecar(&crate::fit::SidecarInputs {
        config: record.config,
        config_text: record.config_text,
        model: record.model,
        problem,
        data: data_digests,
        roles: record.roles,
        sweep_point: record.sweep_point,
        partition: record.partition.clone(),
        forcing_interpolation: record.forcing_interpolation.to_vec(),
    }, out)
    .unwrap_or_else(|e| crate::fit::abandon_method(out, format!("error: {e}")));
    write_json(crate::fit_store::FIT_META_FILE, &sidecar)
        .unwrap_or_else(|e| crate::fit::abandon_method(out, format!("error: {e}")));
    // The command's own policy: a forcing refusal kept at any point of the
    // run fails it here.
    if let Some(message) = forcing.refused() {
        crate::fit::abandon_method(out, message);
    }

    // The method is done: its report is the event log's last line, so it is
    // written, and passed on, before the run is sealed.
    let method_record = out.end_method().expect("the method was begun before its dispatch");
    match crate::fit::completed_outcome(method_name, &folder, &folder, method_record, ran.warmup,
        method_elapsed.as_secs_f64(), model)
    {
        Ok(outcome) => out.method_report(&outcome),
        Err(e) => out.say(format_args!("warning: the run's report could not be built: {e}")),
    }
    // The run's summary, as `fit summary` builds it from the run's files,
    // stored with them.
    let summary = crate::fit::fit_summary::run_entry(&folder, model)
        .map(|(report, row)| crate::fit::run_summary::stored(&report, row.as_ref()))
        .and_then(|s| {
            files.put(crate::fit::run_summary::FILE, &crate::fit::run_summary::to_bytes(&s))
                .map_err(|e| format!("cannot write {}: {e}", crate::fit::run_summary::FILE))
        });
    if let Err(e) = summary {
        crate::fit::abandon_method(out, format!("error: the run's summary: {e}"));
    }
    if let Some(StartInput::File { file }) = starts.source.as_ref().map(|s| &s.input) {
        let name = format!("inputs/starts.{}", file.ext);
        if let Err(e) = files.put(&name, &file.bytes()) {
            crate::fit::abandon_method(out, format!("error: {e}"));
        }
    }
    let starts_ext = match starts.source.as_ref().map(|s| &s.input) {
        Some(StartInput::File { file }) => Some(file.ext.clone()),
        _ => None,
    };
    let plan = PlannedMethod::of(&method.algorithm);
    if let Err(e) = live.declare(method_name, &plan, chain_count(&method.algorithm), starts_ext.as_deref()) {
        crate::fit::abandon_method(out, format!("error: storing the run's files: {e}"));
    }
    out.release_failure();
    let run = live.take().expect("the run is held until the method ends");
    let stored = match run.finish().map_err(|e| e.to_string()) {
        Ok(s) => s,
        Err(e) => {
            let _ = out.close_events();
            return Err(e);
        }
    };
    out.method_committed();
    out.milestone("stored", format!("{} \u{b7} {} \u{b7} {:.1}s", method_name,
        relative(stored.folder(), store_root), method_elapsed.as_secs_f64()));
    if let Some(hint) = ran.stored_hint {
        out.hint(hint);
    }
    if let Err(e) = out.close_events() {
        out.say(format_args!("warning: {e}"));
    }
    Ok(())
}

/// The number of chains a run of `algorithm` has, as its files are numbered.
fn chain_count(algorithm: &Algorithm) -> u32 {
    u32::try_from(algorithm.chains()).expect("a fit has fewer than 2^32 chains")
}

/// `camdl fit starts`: materialize a `fit.toml`'s chain starting points to a
/// `point_id`-indexed TSV (stdout or `--output`) without writing to the run
/// store or running a particle filter.
#[expect(
    clippy::disallowed_methods,
    reason = "camdl fit starts stores no artifact and reads the user-supplied fit.toml directly, matching `camdl design lhs`"
)]
pub fn cmd_fit_starts(a: &crate::args::FitStartsArgs, compile: crate::util::CompileSettings) {
    use crate::fit::starts::{ChainStarts, Point, Spread};
    let out = crate::out::Out::new(false);
    let fit_path = a.config.to_string_lossy().into_owned();
    let config_text = std::fs::read_to_string(&a.config).unwrap_or_else(|e| {
        out.fail(format!("error: cannot read {fit_path}: {e}"));
    });
    let mut config = config_v2::FitConfig::parse_anchored_at(&config_text, &a.config, &a.config)
        .unwrap_or_else(|e| out.fail(format!("error: {e}")));

    // Install forcing policy before compiling or checking params.
    let forcing = crate::forcing_extrapolation::ForcingPolicy::new(
        config.problem.config.allow_forcing_extrapolation,
    );
    let _forcing_route = forcing.install();

    // Seed rules matching `fit run` (`fit/run_config.rs:474-482`).
    if a.seed.is_some() && config.inference.fit_seeds.is_some() {
        out.fail(format!(
            "error: --seed sets the single seed of a fit, and {fit_path} declares \
             `fit_seeds`, which replaces it, so the flag would change nothing. Drop \
             --seed, or delete `fit_seeds` from the file."
        ));
    }
    let seed: u64 = match &config.inference.fit_seeds {
        None => a.seed.unwrap_or(1),
        Some(list) if list.len() == 1 => list[0],
        Some(list) if list.is_empty() => {
            out.fail(format!("error: {fit_path}: `fit_seeds` is empty."));
        }
        Some(list) => {
            out.fail(format!(
                "error: `camdl fit starts` writes one table for one seed, and {fit_path} \
                 declares {} seeds in `fit_seeds`. Remove `fit_seeds` and pass `--seed <N>`, \
                 or run on a single-seed config.",
                list.len(),
            ));
        }
    };

    if config.problem.estimate.is_empty() {
        out.fail(format!(
            "error: {fit_path}: the fit config estimates no parameter, so there is nothing \
             to draw. Name the parameters to estimate in [estimate]."
        ));
    }

    // Compile model without state-Jacobian (starts never differentiate) and
    // without touching the run store.
    let (compiled_ir, _ir_tmp) =
        crate::util::resolve_ir_path(&config.problem.model.camdl, false, compile)
            .unwrap_or_else(|e| out.fail(format!("error: {e}")));
    // Observation anchors read [data] only when the model or config declares
    // one (`obs_anchor::fit_resolves`).
    let compiled_ir =
        crate::fit::resolve_anchors_into_temp_ir(Some(&out), &compiled_ir, &config.problem)
            .unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let (compiled_ir, _tables) =
        crate::fit::bind_tables_into_temp_ir(Some(&out), &compiled_ir, &config.problem)
            .unwrap_or_else(|e| out.fail(format!("error: {fit_path}: {e}")));
    config.problem.compiled_ir = Some(compiled_ir.clone());

    let (model, _) = crate::util::load_ir(&compiled_ir)
        .unwrap_or_else(|e| out.fail(format!("error: {e}")));
    config
        .problem
        .expand_fixed_from_scenario(&model)
        .unwrap_or_else(|e| out.fail(format!("error: {e}")));

    // Validate start boxes, scales, and prior/transform compatibility.
    if let Err(e) = crate::fit::runner::validate_prior_transform_compat(&config.problem.estimate, &model) {
        out.fail(format!("error: {e}"));
    }
    if let Err(e) = crate::fit::runner::validate_start_boxes(&config.problem.estimate, &model) {
        out.fail(format!("error: {e}"));
    }

    // Resolve starts rule: `--starts` overrides `[method].starts`, then
    // `--starts-chains` / `--starts-top` / `--starts-jitter` /
    // `--starts-distinct-origins` qualify it, else default through `default_starts`.
    let mut explicit_rule = a
        .starts
        .clone()
        .or_else(|| config.inference.method.as_ref().and_then(|m| m.starts.clone()));
    if let Some(subset) = &a.starts_chains {
        explicit_rule = Some(
            crate::fit::starts::apply_starts_chains(explicit_rule, subset, "fit starts")
                .unwrap_or_else(|e| out.fail(format!("error: {e}"))),
        );
    }
    explicit_rule = crate::fit::starts::apply_from_fit_options(
        explicit_rule,
        a.starts_top,
        a.starts_jitter,
        a.starts_distinct_origins,
        "fit starts",
    )
    .unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let starts_seed: u64 = a
        .starts_seed
        .or_else(|| config.inference.method.as_ref().and_then(|m| m.starts_seed))
        .unwrap_or(seed);
    let starts_resolution = match explicit_rule {
        Some(rule) => config_v2::StartsResolution::Declared(rule),
        None => {
            let names: Vec<String> = config.problem.estimate.keys().cloned().collect();
            config_v2::default_starts(&names, &config.problem.estimate, &model)
        }
    };
    let starts_rule = starts_resolution.rule();
    if a.allow_nonconverged_source {
        if let Err(e) = crate::fit::chain_starts::refuse_inert_allow_nonconverged(&starts_rule, "fit starts") {
            out.fail(format!("error: {e}"));
        }
    }

    // Open an existing store read-only ONLY if one exists (never create a
    // store directory). Needed only for sourced rules naming a stored handle.
    let store_root = a
        .store
        .clone()
        .or_else(|| config.problem.store.as_ref().map(std::path::PathBuf::from));
    let fit_store = match &store_root {
        Some(p) => crate::camdl_store::open_existing(p),
        None => crate::camdl_store::open_existing(&crate::camdl_store::read_root()),
    };
    let resolved_starts = crate::fit::chain_starts::resolve_starts(
        &starts_rule,
        a.allow_nonconverged_source,
        fit_store.as_ref(),
    )
    .unwrap_or_else(|e| out.fail(format!("error: {e}")));

    // Effective row count: 1 unique row for point rules; n_chains for spread
    // rules (required via --chains if the file has no [method]).
    let requested_chains = a
        .chains
        .or_else(|| config.inference.method.as_ref().map(|m| m.algorithm.chains()));
    let is_nlopt = config.inference.method.as_ref().is_some_and(|m| {
        matches!(
            m.algorithm,
            Algorithm::NlSbplx(_) | Algorithm::NlBobyqa(_) | Algorithm::NlLbfgs(_)
        )
    });
    let (effective_rows, point_collapse_note) = if starts_rule.is_point() {
        let note = match requested_chains {
            Some(k) if k > 1 && !is_nlopt => Some(format!(
                "starts = \"{}\" puts all {k} chains at one point; writing 1 unique row",
                starts_rule.tag(),
            )),
            _ => None,
        };
        (1usize, note)
    } else {
        let n = requested_chains.unwrap_or_else(|| {
            out.fail(format!(
                "error: {fit_path} declares no [method] table and --chains was not given; \
                 pass `--chains <N>` for spread rule `starts = {}`.",
                starts_rule.spelled(),
            ))
        });
        if n == 0 {
            out.fail("error: --chains must be at least 1.");
        }
        (n, None)
    };

    // Shared parameter/layout/compiled seam with `fit run` (no observation load).
    let prepared = crate::fit::runner::prepare_start_inputs(&config.problem)
        .unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let drawn = crate::fit::runner::draw_chain_starts_from_prepared(
        &prepared,
        &config.problem.estimate,
        &resolved_starts,
        effective_rows,
        starts_seed,
    )
    .unwrap_or_else(|e| out.fail(format!("error: {e}")));

    // Emit stderr metadata summary (never stdout).
    out.say(format_args!("starts: {}", starts_resolution.describe()));
    if starts_seed != seed {
        out.say(format_args!("seed: {seed} · starts_seed: {starts_seed} · rows: {}", drawn.starts.len()));
    } else {
        out.say(format_args!("seed: {seed} · rows: {}", drawn.starts.len()));
    }
    if let Some(note) = point_collapse_note {
        out.say(format_args!("{} {note}", crate::out::paint::note_tag()));
    }
    for note in crate::fit::chain_starts::from_fit_selection_notes(&drawn) {
        out.say(format_args!("{} {note}", crate::out::paint::note_tag()));
    }
    let unused_starts =
        crate::fit::chain_starts::unused_written_starts(&config.problem.estimate, &resolved_starts);
    if !unused_starts.is_empty() {
        let note = crate::fit::report::unused_starts_note(starts_rule.tag(), &unused_starts);
        out.say(format_args!("{} {note}", crate::out::paint::note_tag()));
    }
    let priors: Vec<(String, sim::inference::pmmh::Prior)> = prepared
        .layout
        .estimated()
        .iter()
        .map(|s| {
            (
                s.name.clone(),
                crate::fit::runner::resolve_prior(&s.name, &config.problem.estimate, &prepared.resolved.model).0,
            )
        })
        .collect();
    let unused_boxes = crate::fit::chain_starts::unused_start_boxes_and_scales(
        &config.problem.estimate,
        &resolved_starts,
        &priors,
    );
    if !unused_boxes.is_empty() {
        let note = crate::fit::chain_starts::format_unused_start_boxes_note(
            &starts_rule,
            &unused_boxes,
        );
        out.say(format_args!("{} {note}", crate::out::paint::note_tag()));
    }
    for note in crate::fit::chain_starts::check_params_redraw_notes(&drawn, "row") {
        out.say(format_args!("{} {note}", crate::out::paint::note_tag()));
    }
    if matches!(starts_rule, ChainStarts::Spread(Spread::FromPosterior { .. })) {
        let distinct: std::collections::HashSet<Vec<u64>> = drawn
            .starts
            .iter()
            .map(|cs| {
                prepared
                    .layout
                    .estimated()
                    .iter()
                    .map(|s| cs.values[&s.name].to_bits())
                    .collect()
            })
            .collect();
        if distinct.len() < drawn.starts.len() {
            out.say(format_args!(
                "{} from_posterior reused rows across chains; `--sweep-file` refuses duplicate rows.",
                crate::out::paint::note_tag(),
            ));
        }
    }

    // Per-parameter draw source and scale lines on stderr.
    let show_end = |x: f64| {
        if x.is_infinite() {
            if x > 0.0 { "∞".to_string() } else { "−∞".to_string() }
        } else {
            format!("{x}")
        }
    };
    for spec in prepared.layout.estimated() {
        let est = config.problem.estimate.get(&spec.name);
        let ir_param = prepared
            .resolved
            .model
            .parameters
            .iter()
            .find(|p| p.name == spec.name);
        let prior = priors
            .iter()
            .find(|(n, _)| n == &spec.name)
            .map(|(_, p)| p);
        let has_sampleable_prior = prior
            .map(|p| {
                !matches!(p, sim::inference::pmmh::Prior::Fixed(sim::inference::prior::Density::Flat))
                    && !p.is_hierarchical()
            })
            .unwrap_or(false);
        let detail = match &starts_rule {
            ChainStarts::Point(Point::Declared) => "written start".to_string(),
            ChainStarts::Point(Point::FromMle { .. }) => "mle".to_string(),
            ChainStarts::Point(Point::FromParams { .. }) => "params".to_string(),
            ChainStarts::Spread(Spread::FromTable { .. }) => "table".to_string(),
            ChainStarts::Spread(Spread::FromPosterior { .. }) => "posterior".to_string(),
            ChainStarts::Spread(Spread::FromFit { .. }) => "from_fit".to_string(),
            ChainStarts::Spread(Spread::FromProfile { .. }) => "from_profile".to_string(),
            ChainStarts::Spread(Spread::FromPrior) if has_sampleable_prior => {
                let (lo, hi) = spec.bounds();
                format!("prior (truncated to [{}, {}])", show_end(lo), show_end(hi))
            }
            ChainStarts::Spread(
                Spread::Uniform | Spread::UniformUnconstrained | Spread::Lhs | Spread::FromPrior,
            ) => {
                let (box_src, (lo, hi)) = match est.and_then(|e| e.starts) {
                    Some(b) => ("starts box", b),
                    None => ("bounds box", spec.bounds()),
                };
                let scale_str = match (est, ir_param) {
                    (Some(e), Some(p)) => {
                        let scale = crate::fit::runner::resolve_start_scale(e, p, &starts_rule)
                            .map(|s| s.as_str())
                            .unwrap_or("linear");
                        let origin = if e.start_scale.is_some() { "explicit" } else { "kind-derived" };
                        format!("scale={scale} ({origin})")
                    }
                    _ => "scale=linear".to_string(),
                };
                format!("{box_src} [{}, {}] · {scale_str}", show_end(lo), show_end(hi))
            }
        };
        out.say(format_args!("  {:16} {detail}", spec.name));
    }

    // Format TSV: `point_id\t[origin\tparent_chain\t]<sorted params...>`, no `#` comments, Ryu round-trip.
    let include_lineage = matches!(starts_rule, ChainStarts::Spread(Spread::FromFit { .. }));
    let mut tsv = String::from(crate::sweep::POINT_ID_COLUMN);
    if include_lineage {
        tsv.push_str("\torigin\tparent_chain");
    }
    for spec in prepared.layout.estimated() {
        tsv.push('\t');
        tsv.push_str(&spec.name);
    }
    tsv.push('\n');
    for (point_id, cs) in drawn.starts.iter().enumerate() {
        tsv.push_str(&point_id.to_string());
        if include_lineage {
            tsv.push('\t');
            tsv.push_str(&cs.origin);
            tsv.push('\t');
            if let Some(parent) = cs.parent_chain {
                tsv.push_str(&parent.to_string());
            }
        }
        for spec in prepared.layout.estimated() {
            tsv.push('\t');
            tsv.push_str(&cs.values[&spec.name].to_string());
        }
        tsv.push('\n');
    }

    match &a.output {
        None => out.data_raw(tsv),
        Some(path) => {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    if let Err(e) = std::fs::create_dir_all(parent) {
                        out.fail(format!("error: cannot create directory for {}: {e}", path.display()));
                    }
                }
            }
            std::fs::write(path, tsv).unwrap_or_else(|e| {
                out.fail(format!("error: cannot write {}: {e}", path.display()));
            });
            out.milestone(
                "wrote",
                format!(
                    "{} · {} rows × {} parameters",
                    path.display(),
                    drawn.starts.len(),
                    prepared.layout.estimated().len(),
                ),
            );
        }
    }
}

#[cfg(test)]
mod tests;
