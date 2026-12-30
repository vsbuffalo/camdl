//! `ResolvedProfileConfig`: the one resolved configuration of a `camdl
//! profile`, from which both every profile point's identity
//! (`crate::profile_store::ProfilePointIdentity`) and what each cell runs are
//! built.
//!
//! ```text
//! ProfileInvocation ──split──► declared │ execution │ exports │ request │ given
//!                                  │
//!                               resolve (here) ──► ResolvedProfileConfig
//! ```
//!
//! [`resolve`] takes the declared inputs of `profile` (`crate::args::ProfileArgs`,
//! split by its `#[derive(Inputs)]`) apart in full, so an input added to the
//! command does not compile until it is placed here. The algorithm and
//! backend are parsed, the IF2 defaults applied (`--iterations`, `--cooling`,
//! `--cooling-target-iters`), the `--fit` argument resolved once
//! ([`crate::fit_store::FitArg::read`]), its `[config] allow_degenerate_rates`
//! and `allow_forcing_extrapolation` folded with the flags, its nl-* method's
//! budget and `[method] starts` read, the starts rule in force decided
//! (`--starts`, else the fit's, qualified by `--starts-chains`) and `--seeds`
//! expanded. `--data` and `--obs`, which the problem `--fit` names sets, are
//! refused before the split ([`refuse_data_beside_fit`]).

use crate::args::types::{RwSd, SweepSpec};
use crate::fit::fitted_model::FittedSettings;
use crate::fit_store::FitArg as FitProblem;
use crate::pfilter_config::ScenarioFlags;
use crate::profile::ProfileAlgo;

/// The resolved configuration of one `camdl profile`.
pub(crate) struct ResolvedProfileConfig {
    /// The model file as named.
    pub model_path: String,
    /// The settings every compile of the model runs under (`--no-licm`).
    pub compile: crate::util::CompileSettings,
    /// The `--algorithm` / `--backend` combination, from the method registry.
    pub method: &'static crate::fit::methods::InferenceMethod,
    /// What each cell runs: IF2, or an nl-* optimizer.
    pub algo: ProfileAlgo,
    /// The fit `--fit` names, read once: its problem supplies the estimated
    /// set and its bounds and priors, `[fixed]`, the scenario selection, the
    /// data, the written `[config] dt`, the holdout, the objective,
    /// `[[simplex_groups]]` and the two policies below. [`resolve`] refuses a
    /// profile without `--fit`, so it returns this as `Some`.
    pub fit: Option<FitProblem>,
    /// `--allow-degenerate-rates`, or the fit's `[config]
    /// allow_degenerate_rates`: carried on the compiled model every cell runs.
    pub eval: sim::EvalSettings,
    /// `--allow-forcing-extrapolation`, or the fit's `[config]
    /// allow_forcing_extrapolation`: the policy every cell runs under and every
    /// record names.
    pub forcing: crate::forcing_extrapolation::ForcingPolicy,
    /// `--scenario`, `--enable`, `--disable`, as given.
    pub scenario: ScenarioFlags,
    /// `--fixed NAME=VALUE`, as given.
    pub fixed_cli: Vec<(String, f64)>,
    /// `--fixed-file`, as given.
    pub fixed_files: Vec<std::path::PathBuf>,
    /// `--table NAME=FILE`, as given.
    pub tables: Vec<(String, std::path::PathBuf)>,
    /// `--dt`, checked against the model's declared step by the one dt rule.
    pub dt: Option<f64>,
    /// `--sweep`: the focal axes and their values (empty when `--sweep-file` is used).
    pub sweep: Vec<SweepSpec>,
    /// `--sweep-file`: explicit multi-parameter design TSV (mutually exclusive with `--sweep`).
    pub sweep_file: Option<std::path::PathBuf>,
    /// `--particles` on an IF2 cell (or inherited from an IF2 `--fit`
    /// `[method]`); 0 on an nl-* cell, which runs no particle filter.
    pub particles: usize,
    /// `--iterations`, else an IF2 `--fit` `[method]`'s `iterations`, else the
    /// profile default.
    pub iterations: usize,
    /// `--cooling` reached at `--cooling-target-iters`, else an IF2 `--fit`
    /// `[method]`'s, else the defaults: the schedule a fit's `cooling` would
    /// mean.
    pub cooling: sim::inference::if2::CoolingSchedule,
    /// Where each IF2 setting came from (`--flag`, `--fit [method]`, or
    /// `default`), for the startup banner.
    pub if2_sources: If2SettingSources,
    /// `--n-starts`: how many starts each cell runs.
    pub n_starts: usize,
    /// The starts rule in force, before its default is decided against the
    /// estimated set.
    pub starts: DeclaredStarts,
    /// Dedicated seed for start generation (`--starts-seed`, else `--fit`
    /// `[method] starts_seed`, else `--seed`).
    pub starts_seed: u64,
    /// An nl-* cell's optimizer budget.
    pub nlopt: NloptBudget,
    /// `--rw-sd`: the estimated set and each IF2 step, or `auto`.
    pub rw_sd: Option<RwSd>,
    /// `--seed`: default cell seed (when `--seeds` is absent) and fallback for
    /// `starts_seed`.
    pub seed: u64,
    /// `--seeds`, else the single `--seed`. One set of leaves each.
    pub seeds: Vec<u64>,
    /// `--pf-max-substeps`, as given (the method level keys it as given).
    pub pf_max_substeps: Option<u64>,
    /// `--binomial`; `None` when not given.
    pub binomial: Option<sim::rng::BinomialAlgorithm>,
}

/// Where an IF2 per-cell setting came from, reported at startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SettingSource {
    Cli(&'static str),
    FitMethod,
    Default,
}

impl SettingSource {
    pub(crate) fn label(self) -> &'static str {
        match self {
            SettingSource::Cli(flag) => flag,
            SettingSource::FitMethod => "--fit [method]",
            SettingSource::Default => "profile default",
        }
    }
}

/// Sources of the four IF2 per-cell settings (`particles`, `iterations`,
/// `cooling`, `cooling_target_iters`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct If2SettingSources {
    pub particles: SettingSource,
    pub iterations: SettingSource,
    pub cooling: SettingSource,
    pub cooling_target_iters: SettingSource,
}

/// The starts rule as declared: `--starts`, else the fit's `[method]
/// starts`, qualified by `--starts-chains` / `--starts-top` / `--starts-jitter`
/// / `--starts-distinct-origins`; `None` leaves the default to be decided
/// against the estimated set.
pub(crate) struct DeclaredStarts {
    pub rule: Option<crate::fit::starts::ChainStarts>,
    /// Where it came from, for the startup line.
    pub from: &'static str,
    /// `--allow-nonconverged-source`: a source fit whose verdict is not
    /// converged is used rather than refused. It decides whether the profile
    /// starts, never what it computes.
    pub allow_nonconverged_source: bool,
}

/// An nl-* cell's `xtol_rel` and evaluation budget: the fit's nl-* method's,
/// else the profile defaults.
pub(crate) struct NloptBudget {
    pub tolerance: f64,
    pub max_evals: usize,
    /// Whether they are the fit's.
    pub from_fit: bool,
}

/// How `profile` computes, never what: the thread budget and how the data's
/// time column is read.
pub(crate) struct CellExecution {
    /// `--parallel` / CAMDL_PARALLEL: the scoped pool's size (0 = the global
    /// pool, every core).
    pub parallel: usize,
    /// `--time-format`: a format the column does not hold is refused.
    pub time_format: crate::caltime_load::TimeFormat,
}

/// The execution inputs that decide only whether a profile may run.
pub(crate) struct ProfileGates {
    /// `--backend`: each algorithm runs on one backend, so it is checked
    /// against the algorithm and selects nothing.
    pub backend: Option<String>,
    /// `--allow-nonconverged-source`.
    pub allow_nonconverged_source: bool,
}

/// Refuses `--data` and `--obs`, which the problem `--fit` names sets, each
/// naming what to write instead. They are skip-class inputs, which the split
/// does not carry, so they are read here, before it.
pub(crate) fn refuse_data_beside_fit(a: &crate::args::ProfileArgs, out: &crate::out::Out) {
    if !a.data.is_empty() {
        out.fail("error: --data binds data beside --fit, whose problem names its own data; \
            put the data in the fit file's [data].");
    }
    if a.obs.is_some() {
        out.fail("error: --obs selects a stream beside --fit, whose problem binds its own streams; \
            bind the streams in the fit file's [data.observations].");
    }
}

/// The fit file `--fit` names, read and parsed once; `None` for a stored fit's
/// handle, which is read from the run store once the store is known.
pub(crate) fn read_fit_file(fit: Option<&std::path::Path>) -> Result<Option<FitProblem>, String> {
    let Some(path) = fit else { return Ok(None) };
    let text = path.to_string_lossy();
    if !crate::fit_store::is_config_file(&text) {
        return Ok(None);
    }
    FitProblem::read(&text, None).map(Some)
}

/// Resolve `profile`'s configuration from its declared inputs, the `--fit`
/// handle's problem and the defaults, under the compile settings `compile`;
/// refuse (through `out`) a combination that cannot run. `--backend` and
/// `--allow-nonconverged-source` are execution inputs, given apart: each
/// decides only whether the profile may run. `fit_file` is the fit file
/// `--fit` names, already read ([`read_fit_file`]); a stored fit is read in the
/// run store at `store_root`. `from_manifest` is the manifest
/// `--from-manifest` names, read before `--manifest` was claimed; its one fit
/// run is read as `--fit <run>` reads it. Returns the values and the forcing
/// policy's installation, held for the command.
pub(crate) fn resolve(
    declared: crate::args::ProfileDeclared,
    gates: ProfileGates,
    compile: crate::util::CompileSettings,
    out: &crate::out::Out,
    fit_file: Option<FitProblem>,
    from_manifest: Option<crate::resolve_file::FromManifest>,
    store_root: &std::path::Path,
) -> (ResolvedProfileConfig, crate::forcing_extrapolation::Installed) {
    use crate::profile::PROFILE_NO_PMMH;
    let (
        model,
        model_overrides,
        scenario,
        inference,
        fit,
        _from_manifest,
        sweep,
        sweep_file,
        particles,
        iterations,
        n_starts,
        starts,
        starts_seed,
        starts_chains,
        starts_top,
        starts_jitter,
        starts_distinct_origins,
        cooling,
        cooling_target_iters,
        rw_sd,
        seeds,
        algorithm,
    ) = declared.into_parts();
    // A fit run named by a manifest is read by its run id, as `--fit <run>`.
    let fit = match &from_manifest {
        Some(m) => Some(std::path::PathBuf::from(m.fit_run(store_root).unwrap_or_else(|e| out.fail(format!("error: {e}"))))),
        None => fit,
    };
    let (fixed_cli, fixed_files, table) = model_overrides.into_parts();
    let (scenario, enable, disable) = scenario.into_parts();
    let (dt, seed, allow_degenerate_rates, forcing_extrapolation, pf_max_substeps, binomial) = inference.into_parts();
    let (allow_forcing_extrapolation,) = forcing_extrapolation.into_parts();
    let ProfileGates { backend, allow_nonconverged_source } = gates;

    // Refused on any backend (even before reading `--fit`), so
    // `--algorithm pmmh --backend ode` always gets the same explanation.
    if algorithm.as_deref().and_then(crate::fit::methods::parse_algorithm)
        == Some(crate::run_meta::FitAlgorithm::Pmmh)
    {
        out.fail(format!("error: --algorithm pmmh is not accepted: {PROFILE_NO_PMMH}"));
    }

    // A profile's problem is a stored fit problem: the one a fit file poses,
    // or a stored fit's. Flags do not pose one.
    let Some(fit) = fit else {
        out.fail(
            "error: a profile is of a fit problem: pass `--fit FIT.toml` (the problem the file poses, \
             stored as `camdl fit run` stores it) or `--fit @RUN` (a stored fit's). A problem posed \
             by `--data` and the other flags alone is not accepted yet.",
        );
    };
    let fit = Some(fit);

    // The fit `--fit` names: the file already read, or a stored fit, read
    // here from the store this profile is stored in. Read before algorithm /
    // backend selection so an omitted `--algorithm` / `--backend` inherits a
    // profile-supported `[method]` from the fit config.
    crate::fit_store::set_reader_root(store_root.to_path_buf());
    let fit_store = crate::camdl_store::open_existing(store_root);
    let fit: Option<FitProblem> = fit.as_ref().map(|handle| {
        fit_file.unwrap_or_else(|| FitProblem::read(&handle.to_string_lossy(), fit_store.as_ref()).unwrap_or_else(|e| {
            out.fail(format!("error: --fit {}: {e}", handle.display()));
        }))
    });
    let fit_method = fit.as_ref().and_then(|f| f.config.inference.method.as_ref());
    let fit_profile_method: Option<(&'static str, &'static str)> = fit_method.and_then(|m| {
        use crate::fit::config_v2::Algorithm;
        match &m.algorithm {
            Algorithm::IF2 { .. } => Some(("if2", "chain_binomial")),
            Algorithm::NlSbplx(_) => Some(("nl-sbplx", "ode")),
            Algorithm::NlBobyqa(_) => Some(("nl-bobyqa", "ode")),
            Algorithm::NlLbfgs(_) => Some(("nl-lbfgs", "ode")),
            Algorithm::PMMH { .. } | Algorithm::PGAS { .. } | Algorithm::Mh { .. } => None,
        }
    });

    // Parse the CLI strings (or inherited `--fit` `[method]`) into the typed
    // registry entry (the string boundary); all downstream dispatch reads the
    // typed FitAlgorithm / InferenceBackend.
    let inherited_algo = algorithm.is_none() && fit_profile_method.is_some();
    let algo_name = algorithm
        .as_deref()
        .or_else(|| fit_profile_method.map(|(a, _)| a))
        .unwrap_or("if2");
    let inherited_backend = backend.is_none() && algorithm.is_none() && fit_profile_method.is_some();
    let backend_name = match backend.as_deref() {
        Some(b) => b,
        None if algorithm.is_none() => fit_profile_method.map(|(_, b)| b).unwrap_or("chain_binomial"),
        None => match crate::fit::methods::parse_algorithm(algo_name) {
            Some(
                crate::run_meta::FitAlgorithm::NlSbplx
                | crate::run_meta::FitAlgorithm::NlBobyqa
                | crate::run_meta::FitAlgorithm::NlLbfgs,
            ) => "ode",
            _ => "chain_binomial",
        },
    };
    let method = crate::fit::methods::parse_combo(algo_name, backend_name).unwrap_or_else(|msg| {
        out.fail(format!("error: {}", msg));
    });
    let algo = match method.algorithm {
        crate::run_meta::FitAlgorithm::If2 => ProfileAlgo::If2,
        crate::run_meta::FitAlgorithm::NlSbplx => ProfileAlgo::Nlopt(sim::inference::deterministic::NloptAlgorithm::Sbplx),
        crate::run_meta::FitAlgorithm::NlBobyqa => ProfileAlgo::Nlopt(sim::inference::deterministic::NloptAlgorithm::Bobyqa),
        // The same per-cell `optimize_cell` the derivative-free NLopt
        // algorithms use, taking its gradient branch. The forward sensitivity
        // reads the state Jacobian, so an `nl-lbfgs` profile's cells run the
        // compile that carries it (`profile_store::jacobian_compile`).
        crate::run_meta::FitAlgorithm::NlLbfgs => ProfileAlgo::Nlopt(sim::inference::deterministic::NloptAlgorithm::Lbfgs),
        other => {
            out.fail(format!(
                "error: --algorithm = \"{}\" is not yet supported for `camdl profile`. \
                 Currently supported: if2 (chain_binomial), \
                 nl-sbplx (ode), nl-bobyqa (ode), nl-lbfgs (ode).",
                other
            ));
        }
    };
    // Registry-driven caveat for methods carrying a status_note (Beta methods,
    // plus Stable methods with usage guidance — e.g. nl-*). After the profile
    // dispatch, so a refused algorithm is not first shown a caveat.
    crate::fit::methods::emit_status_banner(out, method.algorithm, method.backend, None);

    // The IF2-only flags are refused on an nl-* cell. On an IF2 cell, each of
    // `particles`, `iterations`, `cooling`, and `cooling_target_iters` takes
    // the CLI flag when given, else the `--fit` config's IF2 `[method]` value,
    // else the profile default (`particles` has no default and is required).
    let fit_if2 = match fit_method.map(|m| &m.algorithm) {
        Some(crate::fit::config_v2::Algorithm::IF2 {
            particles: fp,
            iterations: fi,
            cooling: fc,
            cooling_target_iters: ft,
            ..
        }) => Some((*fp, *fi, *fc, *ft)),
        _ => None,
    };
    let (particles, iterations_resolved, cooling_schedule, if2_sources) = match algo {
        ProfileAlgo::If2 => {
            let (p, p_src) = match (particles, fit_if2) {
                (Some(v), _) => (v, SettingSource::Cli("--particles")),
                (None, Some((fp, _, _, _))) => (fp, SettingSource::FitMethod),
                (None, None) => out.fail("error: --particles is required for an if2 profile"),
            };
            let (it, it_src) = match (iterations, fit_if2) {
                (Some(v), _) => (v, SettingSource::Cli("--iterations")),
                (None, Some((_, fi, _, _))) => (fi, SettingSource::FitMethod),
                (None, None) => (crate::profile::PROFILE_DEFAULT_ITERATIONS, SettingSource::Default),
            };
            let (c_val, c_src) = match (cooling, fit_if2) {
                (Some(v), _) => (Some(v), SettingSource::Cli("--cooling")),
                (None, Some((_, _, fc, _))) => (Some(fc), SettingSource::FitMethod),
                (None, None) => (None, SettingSource::Default),
            };
            let (ct_val, ct_src) = match (cooling_target_iters, fit_if2) {
                (Some(v), _) => (Some(v), SettingSource::Cli("--cooling-target-iters")),
                (None, Some((_, _, _, ft))) => (Some(ft), SettingSource::FitMethod),
                (None, None) => (None, SettingSource::Default),
            };
            (
                p,
                it,
                crate::profile::profile_cooling_schedule(c_val, ct_val),
                If2SettingSources {
                    particles: p_src,
                    iterations: it_src,
                    cooling: c_src,
                    cooling_target_iters: ct_src,
                },
            )
        }
        ProfileAlgo::Nlopt(_) => {
            let given = crate::profile::If2Flags {
                particles,
                iterations,
                cooling,
                cooling_target_iters,
                pf_max_substeps,
                binomial,
                rw_sd: rw_sd.as_ref(),
            };
            if let Err(e) = crate::profile::refuse_if2_flags_for_nlopt(&given, algo_name) {
                out.fail(format!("error: {e}"));
            }
            (
                0,
                crate::profile::PROFILE_DEFAULT_ITERATIONS,
                crate::profile::profile_cooling_schedule(None, None),
                If2SettingSources {
                    particles: SettingSource::Default,
                    iterations: SettingSource::Default,
                    cooling: SettingSource::Default,
                    cooling_target_iters: SettingSource::Default,
                },
            )
        }
    };

    if let Some(f) = fit.as_ref() {
        if inherited_algo && inherited_backend {
            out.say(format_args!(
                "profile: using --fit '{}' for priors / bounds / [fixed] and [method] ({} on {})",
                f.handle, method.algorithm, method.backend
            ));
        } else if inherited_algo {
            out.say(format_args!(
                "profile: using --fit '{}' for priors / bounds / [fixed] and [method] algorithm ({})",
                f.handle, method.algorithm
            ));
        } else {
            out.say(format_args!("profile: using --fit '{}' for priors / bounds / [fixed]", f.handle));
        }
        if algorithm.is_none() && fit_profile_method.is_none() {
            if let Some(m) = fit_method {
                use crate::fit::config_v2::Algorithm;
                let non_profile = match &m.algorithm {
                    Algorithm::PMMH { .. } => "pmmh",
                    Algorithm::PGAS { .. } => "pgas",
                    Algorithm::Mh { .. } => "mh",
                    _ => "unknown",
                };
                out.say(format_args!(
                    "profile: --fit '{}' [method] uses '{}' (not a profile optimizer); defaulting to if2 on chain_binomial",
                    f.handle, non_profile
                ));
            }
        }
    }
    let problem = fit.as_ref().map(|f| &f.config.problem);
    // A rate that collapses (a division by an empty compartment, a power to
    // NaN) is 0 under `--allow-degenerate-rates` or the fit's `[config]
    // allow_degenerate_rates`, and an error otherwise. It changes every cell's
    // log-likelihood, so it is applied before any cell runs and keyed in the
    // base identity.
    let settings = problem
        .map(|p| FittedSettings::of(&p.config))
        .unwrap_or_default()
        .with_flags(allow_degenerate_rates, allow_forcing_extrapolation);
    let eval = crate::env::eval_settings(settings.allow_degenerate_rates);
    // A forcing evaluated outside its range holds its end value under
    // `--allow-forcing-extrapolation` or the fit's `[config]
    // allow_forcing_extrapolation`, and is refused otherwise: the
    // policy every cell runs under and every record names, installed for the
    // rest of the command and keyed in the base identity from this value.
    let forcing = crate::forcing_extrapolation::ForcingPolicy::new(settings.allow_forcing_extrapolation);
    let installed = forcing.install();

    // An nl-* cell's optimizer budget: the fit's own, when its [method] is an
    // nl-* optimizer (so a profile of that fit optimizes each cell as the fit
    // did), else the profile's defaults. Recorded in the method identity
    // either way.
    if let Some(m) = fit_method {
        if !m.reparameterizations.is_empty() {
            out.say(format_args!(
                "profile: ignoring [method] reparameterizations ([{}]); profile --fit optimizes in canonical parameters",
                m.reparameterizations.join(", ")
            ));
        }
    }
    let (tolerance, max_evals, from_fit) = crate::profile::nlopt_cell_budget(fit_method.map(|m| &m.algorithm));
    // Where each cell's chains begin: `--starts <spec>` (the rule grammar and
    // typed `ChainStarts` `fit run` takes), else the fit's `[method]
    // starts` (its path sources anchored at the file, as `fit run` reads
    // them), else `fit run`'s default rule, decided once the estimated set is
    // known. `--starts-chains` restricts the rule in force, the file's
    // included, to chains of its `from_posterior` source, by the function
    // `fit run` applies it with.
    let file_starts = fit_method.and_then(|m| m.starts.clone());
    let (rule_in_force, from): (Option<crate::fit::starts::ChainStarts>, &'static str) = match (starts, &file_starts) {
        (Some(rule), _) => (Some(rule), "from --starts"),
        (None, Some(rule)) => (Some(rule.clone()), "from the --fit config's [method] starts"),
        (None, None) => (None, ""),
    };
    let rule = match starts_chains {
        Some(subset) => Some(
            crate::fit::starts::apply_starts_chains(rule_in_force, &subset, "profile")
                .unwrap_or_else(|e| out.fail(format!("error: {e}"))),
        ),
        None => rule_in_force,
    };
    let rule = crate::fit::starts::apply_from_fit_options(
        rule,
        starts_top,
        starts_jitter,
        starts_distinct_origins,
        "profile",
    )
    .unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let starts_seed = starts_seed
        .or_else(|| fit_method.and_then(|m| m.starts_seed))
        .unwrap_or(seed);
    // `--seeds` wins; the default is the single `--seed`.
    let seeds: Vec<u64> = match seeds {
        Some(spec) => spec.expand(),
        None => vec![seed],
    };
    if seeds.is_empty() {
        out.fail("error: --seeds expanded to empty list");
    }

    let resolved = ResolvedProfileConfig {
        model_path: model.to_string_lossy().into_owned(),
        compile,
        method,
        algo,
        fit,
        eval,
        forcing,
        scenario: ScenarioFlags { scenario, enable, disable },
        fixed_cli: fixed_cli.iter().map(|p| (p.name.clone(), p.value)).collect(),
        fixed_files,
        tables: table.iter().map(|t| (t.name.clone(), t.path.clone())).collect(),
        dt,
        sweep,
        sweep_file,
        particles,
        iterations: iterations_resolved,
        cooling: cooling_schedule,
        if2_sources,
        n_starts,
        starts: DeclaredStarts { rule, from, allow_nonconverged_source },
        starts_seed,
        nlopt: NloptBudget { tolerance, max_evals, from_fit },
        rw_sd,
        seed,
        seeds,
        pf_max_substeps,
        binomial,
    };
    (resolved, installed)
}
