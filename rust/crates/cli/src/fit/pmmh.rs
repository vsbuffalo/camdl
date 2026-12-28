//! `camdl fit pmmh` — PMMH posterior sampling.
//!
//! Runs multiple MCMC chains in parallel, each using the bootstrap particle
//! filter as an unbiased likelihood estimator. Outputs per-chain trace files,
//! convergence diagnostics (R̂, ESS), and a summary JSON.

use crate::out::paint::Style;
use score::convergence::ChainIndex;
use crate::fit::state::FitState;
use crate::fit::pf_noise;
use crate::fit::report::{ChainWarmup, SamplingCost, SamplingPlan};
use crate::fit::loglik::LoglikType;
use crate::fit::runner::{self, FitRunConfig, MethodConvergence};
use sim::inference::{
    pmmh::{run_pmmh, Prior, PMMHConfig, PMMHResult, PMMHResumeState},
    diagnostic::{DiagnosticKind, FrozenSampler},
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The kernel behind PMMH's (and `mh`'s) acceptance rate: a random-walk
/// Metropolis–Hastings move on θ. The band the run publishes when it begins
/// and the band its findings apply when it ends both come from here.
pub(crate) const THETA_MOVE_KERNEL: sim::inference::diagnostic::AcceptanceKernel =
    sim::inference::diagnostic::AcceptanceKernel::RandomWalk;

/// Per-method knobs extracted from a `Algorithm::PMMH { ... }` variant by
/// the `camdl fit run` dispatcher and passed verbatim into `run_method`.
/// Mirrors every PMMH field. The config's `iterations` is `n_steps` here,
/// the name `sim::PMMHConfig.n_steps` uses.
pub struct PmmhMethodOpts {
    pub n_chains: usize,
    pub n_particles: usize,
    pub n_steps: usize,
    pub burn_in: usize,
    pub thin: usize,
    pub adapt: bool,
    pub adapt_start: usize,
}

pub(crate) const DEFAULT_BURN_IN: usize = 5000;
const DEFAULT_THIN: usize = 10;

impl PmmhMethodOpts {
    /// Build from an `Algorithm::PMMH { ... }` or `Algorithm::Mh { ... }`
    /// variant. Errors otherwise — caller's responsibility to dispatch.
    pub fn from_algorithm(algorithm: &super::config_v2::Algorithm) -> Result<Self, String> {
        match algorithm {
            super::config_v2::Algorithm::PMMH {
                chains, particles, iterations, burn_in, thin,
                adapt, adapt_start,
                ..
            } => {
                Ok(PmmhMethodOpts {
                    n_chains: *chains,
                    n_particles: *particles,
                    n_steps: *iterations,
                    burn_in: burn_in.unwrap_or(DEFAULT_BURN_IN),
                    thin: thin.unwrap_or(DEFAULT_THIN),
                    adapt: *adapt,
                    adapt_start: *adapt_start,
                })
            }
            // Deterministic-ODE MH reuses the PMMH machinery via `run_method`'s
            // `is_ode_mh` seam. It carries no `particles` (no PF), so
            // `n_particles` is 0 (unused on the deterministic path).
            super::config_v2::Algorithm::Mh {
                chains, iterations, burn_in, thin,
                adapt, adapt_start,
                ..
            } => {
                Ok(PmmhMethodOpts {
                    n_chains: *chains,
                    n_particles: 0,
                    n_steps: *iterations,
                    burn_in: burn_in.unwrap_or(DEFAULT_BURN_IN),
                    thin: thin.unwrap_or(DEFAULT_THIN),
                    adapt: *adapt,
                    adapt_start: *adapt_start,
                })
            }
            other => Err(format!(
                "PmmhMethodOpts::from_algorithm: expected Algorithm::PMMH or Algorithm::Mh, got {}",
                other.method_name())),
        }
    }
}

// See pgas::run_method for the comment on this allow.
#[allow(clippy::too_many_arguments)]
pub fn run_method(
    fit: &super::config_v2::Problem,
    method: &super::config_v2::Method,
    // The method's resolved proposal SDs (`fit::steps::resolve_steps`).
    steps: &super::steps::ResolvedSteps,
    files: &dyn super::output::RunWriter,
    pmmh_opts: PmmhMethodOpts,
    seed: u64,
    force: bool,
    // The leaf `--resume` continues, whose chain files the dispatcher has
    // carried into `files`; `None` for a fresh run.
    resume_base: Option<&Path>,
    // The leaf's resume-compatibility key (`cas::resume_guard`); see
    // `pgas::run_method`.
    resume_guard: &str,
    starts: &super::chain_starts::ResolvedStarts,
    // The base leaf's warm-up record when resuming (`fit::base_warmup`): a
    // resumed chain adapts only over what warm-up its base had left, so its
    // record adds to the base's.
    base_warmup: &[ChainWarmup],
    // Post-fit deterministic ODE dt-check config. `Some` only on the `mh` (ODE)
    // dispatch; PMMH passes `None` (the PF-based dt-check is wired on the IF2
    // path). `--dt-check-strict` is resolved into the config's
    // `threshold_nats` before identity is taken, so no flag rides here.
    dt_check_opt: Option<super::config_v2::DtCheckConfig>,
    // The method's liveness/progress heartbeat, owned by the runner
    // (`fit::method_heartbeat`). Its step is one MCMC iteration.
    heartbeat: &io::HeartbeatGuard,
    // The command's output handle: the checks the run shows are recorded on
    // it, and its findings go to the collector it holds.
    out: &mut crate::out::Out,
) -> Result<(Vec<ChainWarmup>, Vec<usize>, Vec<sim::inference::reparam::MapValidationStats>), String> {
    run_method_with_noise_pairs(
        fit, method, steps, files, pmmh_opts, seed, force, resume_base,
        resume_guard, starts, base_warmup, dt_check_opt, heartbeat, out,
        pf_noise::NOISE_PAIRS,
    )
}

/// What the filter's guard found for one chain's start.
struct GuardedStart {
    /// The start the chain runs from: the first one the filter did not
    /// refuse, or the last one tried when it refused them all.
    start: super::layout::ChainVector,
    /// `start` as a redraw, when it is not the chain's first draw.
    redrawn: Option<super::chain_starts::ChainStart>,
    /// The starts the filter refused before `start`, in order.
    refused: Vec<super::chain_starts::RejectedStart>,
    /// How many starts were evaluated, `start` included.
    attempts: usize,
    /// The filter's answer at `start`.
    first_eval: Result<(), sim::error::SimError>,
}

/// Run the filter once at a chain's start and, while it reports a degenerate
/// swarm and the starts rule can draw again, redraw the start and try again,
/// up to `MAX_START_ATTEMPTS` starts.
///
/// The result depends only on the arguments: attempt `k` evaluates with the
/// chain's seed plus `k`, and the redraw is keyed by `(seed, chain, k)`. The
/// pre-run check calls this for chain 0 to learn the start that chain will
/// run from, and the chain calls it again and arrives at the same start.
#[allow(clippy::too_many_arguments)]
fn guard_start(
    config: &FitRunConfig,
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    starts: &super::chain_starts::ResolvedStarts,
    n_chains: usize,
    chain_id: usize,
    seed: u64,
    n_particles: usize,
    first: super::layout::ChainVector,
) -> Result<GuardedStart, String> {
    let chain_seed = crate::util::derive_chain_seed(seed, chain_id);
    let can_redraw = super::chain_starts::can_redraw(&starts.rule);
    let mut guarded = GuardedStart {
        start: first, redrawn: None, refused: Vec::new(), attempts: 0, first_eval: Ok(()),
    };
    loop {
        let attempt = guarded.attempts;
        guarded.attempts += 1;
        let e = match runner::run_quick_pfilter_with_dt(
            config, guarded.start.as_slice(), n_particles, None, chain_seed.wrapping_add(attempt as u64),
        ) {
            Ok(_) => return Ok(guarded),
            Err(e) => e,
        };
        let sim::error::SimError::PFDegenerate { kind, obs_window, .. } = &e else {
            guarded.first_eval = Err(e);
            return Ok(guarded);
        };
        if !can_redraw || attempt + 1 >= super::chain_starts::MAX_START_ATTEMPTS {
            guarded.first_eval = Err(e);
            return Ok(guarded);
        }
        // Not the error's `elapsed_s`: the reason lands in `chain_starts.tsv`
        // and `diagnostics.json`, whose bytes are the result, not the
        // execution.
        let reason = format!("{:?} at obs_window={}", kind, obs_window);
        let values: std::collections::HashMap<String, f64> = config
            .layout.estimated().iter()
            .map(|spec| (spec.name.clone(), guarded.start.as_slice()[spec.index]))
            .collect();
        guarded.refused.push(super::chain_starts::RejectedStart {
            chain_id, attempt, values, reason, ess: runner::ess_at_refusal(&e),
        });
        let redrawn = super::runner::redraw_chain_start_for(
            config, estimate, starts, n_chains, chain_id, config.starts_seed, attempt + 1,
        )?;
        guarded.refused.extend(redrawn.rejected);
        guarded.start = config.layout.instantiate(&redrawn.start, &super::layout::GridPoint::empty())
            .map_err(|e| format!("chain {}: {e}", ChainIndex(chain_id)))?;
        guarded.redrawn = Some(redrawn.start);
    }
}

#[allow(clippy::too_many_arguments)]
#[expect(clippy::disallowed_methods, reason = "reads back from the running run's folder each chain's `resume_state.bin`, carried in from the base run through the run's `resumed_from` dependency, and the `trace.tsv` files this process wrote there")]
fn run_method_with_noise_pairs(
    fit: &super::config_v2::Problem,
    method: &super::config_v2::Method,
    steps: &super::steps::ResolvedSteps,
    files: &dyn super::output::RunWriter,
    pmmh_opts: PmmhMethodOpts,
    seed: u64,
    force: bool,
    resume_base: Option<&Path>,
    resume_guard: &str,
    starts: &super::chain_starts::ResolvedStarts,
    base_warmup: &[ChainWarmup],
    dt_check_opt: Option<super::config_v2::DtCheckConfig>,
    heartbeat: &io::HeartbeatGuard,
    out: &mut crate::out::Out,
    noise_pairs: usize,
) -> Result<(Vec<ChainWarmup>, Vec<usize>, Vec<sim::inference::reparam::MapValidationStats>), String> {
    // This runner serves `pmmh` and `mh` + `ode`; every label it prints or
    // records is the method that ran, never the runner's name.
    let method_name = method.algorithm.method_name();
    let collector = out.collector();
    let resume = resume_base.is_some();
    let estimate = &fit.estimate;

    let n_chains = pmmh_opts.n_chains;
    let n_steps = pmmh_opts.n_steps;
    let n_particles = pmmh_opts.n_particles;
    let burn_in = pmmh_opts.burn_in;
    let thin = pmmh_opts.thin;
    let adapt = pmmh_opts.adapt;
    let adapt_start = pmmh_opts.adapt_start;

    // Deterministic-ODE Metropolis-Hastings: the method is `Algorithm::Mh`. The MH
    // chain/adaptive-proposal/diagnostics machinery below is shared with PMMH;
    // the only difference is the per-step likelihood evaluation — the
    // deterministic `compute_ode_loglik` instead of the bootstrap particle
    // filter. With no PF the PF-variance preflight is skipped entirely.
    let is_ode_mh = matches!(method.algorithm, super::config_v2::Algorithm::Mh { .. });
    // The class of the log-likelihood the chains' progress reports: a
    // filter's marginal estimate, or the ODE skeleton's.
    let loglik_kind = LoglikType::from(if is_ode_mh {
        crate::run_meta::FitAlgorithm::Mh
    } else {
        crate::run_meta::FitAlgorithm::Pmmh
    });

    // Build FitRunConfig once with the resolved reparameterization plan.
    // PMMH and ODE MH support boxed targets via exact out-of-box rejection and
    // do not require second derivatives.
    let mut config = FitRunConfig::build_with_reparams(
        fit, Some(&method.algorithm), steps,
        &method.reparameterizations,
        sim::inference::parameter_plan::PlanCapabilities::PMMH_OR_MH,
        n_chains, n_particles, 1,
        1.0, 1,
        seed,
    )?;
    config.starts_seed = method.starts_seed.unwrap_or(seed);

    // The registry caveat, with the series length it is about: the data are
    // bound now, so `config.observations` is the series the likelihood sums
    // over. `mh` + `ode` has its caveat said at the dispatch, as every other
    // method does.
    let series_len = config.observations.len();
    if !is_ode_mh {
        super::methods::emit_status_banner(out,
            crate::run_meta::FitAlgorithm::Pmmh, method.algorithm.backend(), Some(series_len));
        if let Some(note) = super::methods::status_note(
            crate::run_meta::FitAlgorithm::Pmmh, method.algorithm.backend())
        {
            out.check(super::report::Check::MethodCaveat {
                method: method_name.to_string(), note: note.to_string(), series_len: Some(series_len),
            });
        }
    }

    let dt = config.if2_config.dt;

    // Deterministic-ODE MH eval inputs, built once and shared (read-only)
    // across all chains. `obs_model` goes behind an `Arc` so each chain's
    // per-step closure can borrow it cheaply for the parallel chain loop. Only
    // populated on the `is_ode_mh` path; PMMH leaves these unused.
    let ode_obs_model: Option<std::sync::Arc<sim::inference::MultiStreamObsModel>> =
        if is_ode_mh {
            Some(std::sync::Arc::new(config.build_obs_model()))
        } else {
            None
        };
    let ode_obs_times: Vec<f64> = if is_ode_mh {
        config.observations.iter().map(|o| o.time).collect()
    } else {
        Vec::new()
    };
    // One step for both: `FitRunConfig` carries the resolved one (dt_rule).
    let ode_dt: f64 = dt;
    // Coarse warm-up step for the deterministic ODE-MH likelihood. Validated
    // up front by `validate_burnin_dt` (prevalence only, a genuine warm-up
    // window, a step larger than dt) so a misconfigured fit fails before any
    // chain runs; the per-substep `events`/`balance` refusal is enforced
    // downstream in `run_ode`. `None` ⇒ `ode_dt` (off).
    let ode_burnin_dt: f64 = if is_ode_mh {
        let burnin_opt = match &method.algorithm {
            super::config_v2::Algorithm::Mh { burnin_dt, .. } => *burnin_dt,
            _ => None,
        };
        let n_interval = ode_obs_model.as_ref().map_or(0, |m| m.n_interval_streams());
        super::config_v2::validate_burnin_dt(
            burnin_opt,
            ode_dt,
            n_interval,
            ode_obs_times.first().copied(),
            config.compiled.model.simulation.t_start,
        )?
    } else {
        ode_dt
    };

    let param_plan = &config.parameter_plan;
    let active_names = param_plan.active_names();

    // Build proposal SDs in active variable order.
    let proposal_sd = build_proposal_sd_for_plan(&config, &active_names)?;

    // Per-chain starting parameters under the resolved `starts` rule
    // (`chain_starts::draw_chain_starts`). `draw_chain_starts_for` runs
    // `check_params` on every chain and redraws where allowed before any
    // pre-run check evaluates.
    let drawn = super::runner::draw_chain_starts_for(&config, estimate, starts, n_chains, config.starts_seed)
        .map_err(|e| format!("{method_name}: {e}"))?;
    for note in super::chain_starts::from_fit_selection_notes(&drawn) {
        out.say(format_args!("  {} {}", crate::out::paint::note_tag(), note));
    }
    for note in super::chain_starts::check_params_redraw_notes(&drawn, "chain") {
        out.say(format_args!("  {} {}", crate::out::paint::note_tag(), note));
    }
    super::runner::refuse_starts_on_an_end(&config, &drawn).map_err(|e| format!("{method_name}: {e}"))?;
    let chain_vecs = drawn.instantiate_all(&config.layout, &super::layout::GridPoint::empty())
        .map_err(|e| format!("{method_name}: {e}"))?;
    let chain_slices: Vec<&[f64]> = chain_vecs.iter().map(|v| v.as_slice()).collect();
    let reparam_validation = param_plan.validate_starts(&chain_slices)
        .map_err(|e| format!("{method_name}: {e}"))?;

    // Preflight: likelihood-noise check (skipped for ODE-MH — deterministic,
    // no PF). Evaluated at the start chain 0 runs from: its first start that
    // passes `check_params` and that the filter's guard does not refuse
    // ([`guard_start`]). It uses its own tagged seed, distinct from every
    // chain's seed.
    if is_ode_mh {
        out.say("\nODE marginal-likelihood check at chain 0 start (deterministic)...");
    } else {
        out.say(format_args!("\npfilter noise check ({} particles, {} evaluation pairs)...",
            n_particles, noise_pairs));
    }
    // The filter's guard is deterministic in the seed, so this is the start
    // chain 0's own guard arrives at below.
    let preflight_start = if is_ode_mh {
        chain_vecs[0].clone()
    } else {
        guard_start(&config, estimate, starts, n_chains, 0, seed, n_particles, chain_vecs[0].clone())?.start
    };
    let preflight_base: &[f64] = preflight_start.as_slice();
    let preflight_params: std::collections::BTreeMap<String, f64> = config.layout.estimated().iter()
        .map(|spec| (spec.name.clone(), preflight_base[spec.index]))
        .collect();
    let preflight_seed = pf_noise::preflight_seed(seed);

    let ll_mean: f64;
    // The measured spread, carried to the method artifact as well as
    // printed. `None` on the ODE-MH path (no filter) and
    // when an evaluation is ruled out (no spread to report).
    let mut pf_noise_check: Option<pf_noise::PfNoiseCheck> = None;
    if is_ode_mh {
        // Deterministic ODE marginal likelihood: a single eval at chain 0's
        // vector — no replicates, no variance (the ODE skeleton is
        // deterministic). A structural failure aborts; any other failure is
        // recorded as −∞, the initial loglik for the FitState, as PMMH
        // records its mean.
        let obs_model = ode_obs_model.as_ref()
            .expect("ode_obs_model built on the is_ode_mh path");
        ll_mean = match sim::inference::compute_ode_loglik(
            &config.compiled, obs_model, &ode_obs_times, ode_dt, preflight_base, ode_burnin_dt,
        ) {
            Ok(ll) => ll,
            Err(e) if e.is_structural() =>
                return Err(format!(
                    "mh: structural error during ODE loglik check at chain 0 start: {}", e)),
            Err(_) => f64::NEG_INFINITY,
        };
        out.say(format_args!("  ODE log L = {:.1} (deterministic; no PF variance)", ll_mean));
    } else {
        // What governs acceptance is the spread of the log-likelihood
        // *difference* between the two θ a Metropolis step compares, so the
        // preflight evaluates pairs: once at chain 0's vector, once at a θ'
        // drawn from the initial proposal, sharing whatever randomness this
        // method's scheme shares. One θ' is drawn and reused across the pairs
        // so the spread is estimator noise and not the curvature of the
        // likelihood surface — see `pf_noise::draw_proposed_theta`.
        let proposed = pf_noise::draw_proposed_theta_with_plan(
            preflight_base, config.layout.estimated(), param_plan, &proposal_sd, preflight_seed)?;
        let (base_lls, proposed_lls) = pf_noise::measure(
            &config, preflight_base, &proposed, n_particles, noise_pairs, preflight_seed,
        ).map_err(|e| format!(
            "pmmh: structural error during PF-noise check at chain 0 start: {}", e))?;
        ll_mean = base_lls.iter().sum::<f64>() / base_lls.len() as f64;

        match pf_noise::summarize(&base_lls, &proposed_lls, n_particles) {
            Some(mut check) => {
                check.theta = preflight_params.clone();
                out.say_raw(format_args!("{}", pf_noise::report(
                    &check,
                    config.layout.estimated().len(),
                    config.observations.len(),
                )));
                out.check(super::report::Check::FilterNoise { check: check.clone() });
                pf_noise_check = Some(check);
            }
            None => {
                // A -inf evaluation is a θ the filter ruled out, not a noise
                // level: there is no spread to take and no ceiling to compute.
                // Say which side it came from, since the two have different
                // fixes — a bad start, versus a proposal whose first move
                // leaves the region the data supports.
                let base_bad = base_lls.iter().any(|l| !l.is_finite());
                let proposed_bad = proposed_lls.iter().any(|l| !l.is_finite());
                let which = match (base_bad, proposed_bad) {
                    (true, true)  => "both the checked θ and the proposed θ'",
                    (true, false) => "the checked θ",
                    _             => "the proposed θ'",
                };
                out.say(format_args!("  log L̂ mean = {:.1}", ll_mean));
                out.say(format_args!("  {tag} — the filter ruled out {} \
                    (log L̂ = -inf),\n    so there is no spread to take and no acceptance \
                    ceiling to report. The chain\n    still runs; its acceptance rate is then \
                    the only evidence on whether it moves.",
                    which,
                    tag = crate::out::paint::stderr().paint("⚠ no noise measurement", Style::Warn)));
            }
        }
    }


    if !force && !resume && files.opened(super::state::FIT_STATE_FILE) {
        out.say(format_args!("{}", crate::out::paint::stderr().paint(&format!(
            "{method_name} results already exist in {}. Use --force to re-run or --resume to continue.",
            files.folder().display()), Style::Warn)));
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    // The audit sidecar, captured before any step runs so a watcher can read
    // the starts while the chains are still going, and rewritten from the
    // final record once they finish. The pre-run write can
    // only say `accepted` — no chain has been refused yet — so the rewrite is
    // what makes the file true, and it is unconditional.
    super::runner::record_chain_starts(out, files, &config, &drawn);
    let retry_accepted: std::sync::Mutex<Vec<Option<super::chain_starts::ChainStart>>> =
        std::sync::Mutex::new(vec![None; n_chains]);
    let retry_rejected: std::sync::Mutex<Vec<super::chain_starts::RejectedStart>> =
        std::sync::Mutex::new(Vec::new());
    let retry_refused: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

    // Resolve priors: fit.toml override → model IR → Flat
    let priors: Vec<Prior> = config.layout.estimated().iter()
        .map(|spec| super::runner::resolve_prior(&spec.name, estimate, &config.model).0)
        .collect();

    // Active interventions + events — see same block in pgas.rs.
    crate::util::print_scheduled_actions_summary(out, &config.model_declared, &config.model);
    crate::util::print_observations_summary(out, &config.model);
    for c in super::report::obs_stream_checks(&config.model) {
        out.check(c);
    }

    let dt = config.if2_config.dt;

    // The resume key: this leaf's CAS identity less its extension dimension
    // (`cas::resume_guard`), so resume accepts a chain state exactly when
    // every input but the iteration count is the one the base ran under.
    let config_hash = resume_guard.to_string();

    // Load resume states if --resume
    let resume_states: Vec<Option<PMMHResumeState>> = if resume {
        let mut states = Vec::with_capacity(n_chains);
        let mut any_failed = false;
        for chain in ChainIndex::all(n_chains) {
            let path: PathBuf = chain.dir_in(files.folder()).join("resume_state.bin");
            match std::fs::read(&path) {
                Ok(data) => match bincode::deserialize::<PMMHResumeState>(&data) {
                    Ok(state) => {
                        if state.config_hash != config_hash {
                            super::abandon_method(out, format!(
                                "error: config hash mismatch for chain {} — \
                                cannot resume. Either the model/data/priors changed \
                                since the original run, or this chain predates a camdl \
                                version that changed how a method's identity is computed \
                                (the 2026-08-23 subtractive-identity change re-keyed \
                                every pgas/pmmh/mh/nuts method). Re-run from scratch \
                                with --force.",
                                chain));
                        }
                        out.say(format_args!("  chain {}: resuming from step {}", chain, state.completed_steps));
                        if !param_plan.has_joint_blocks() {
                            let structural = config.layout.structural_estimated_params();
                            if let Some(gap) = sim::inference::types::z_restore_gaps(
                                &state.param_names, &state.transformed, &structural)
                            {
                                out.say(gap);
                            }
                        }
                        states.push(Some(state));
                    }
                    Err(e) => {
                        out.say(format_args!("error: cannot deserialize resume state for chain {}: {}. \
                            Resume state format may have changed — re-run with --force.", chain, e));
                        any_failed = true;
                        states.push(None);
                    }
                }
                Err(_) => {
                    out.say(format_args!("error: no resume state file for chain {} ({})",
                        chain, path.display()));
                    any_failed = true;
                    states.push(None);
                }
            }
        }
        if any_failed {
            super::abandon_method(out,
                "error: --resume requires resume state files for all chains.\n  \
                 These are written automatically at the end of every PMMH run.\n  \
                 If the original run was interrupted before saving, use --force to \
                 start fresh.".to_string());
        }
        states
    } else {
        vec![None; n_chains]
    };

    // The ODE path runs no particle filter, so it has no particle count.
    let particles = if is_ode_mh { String::new() } else { format!(" × {n_particles} particles") };
    out.say(format_args!("\n{method_name}: {n_chains} chains × {n_steps} steps{particles}, \
               burn_in={burn_in}, thin={thin}, adapt={adapt}"));
    if !method.reparameterizations.is_empty() {
        out.say(format_args!("  reparameterizations: [{}]", method.reparameterizations.join(", ")));
    }
    let launch_rows = config.steps.launch_rows();
    out.say(format_args!("  proposal_sd (transformed): [{}]",
        active_names.iter().zip(&proposal_sd)
            .map(|(name, &sd)| {
                let tag = launch_rows.get(name).map(|(_, from, _)| match from {
                    super::steps::StepFrom::Written => "written",
                    super::steps::StepFrom::Default => "default",
                });
                match tag {
                    Some(t) if !method.reparameterizations.is_empty() => format!("{name}={sd:.4} ({t})"),
                    _ => format!("{name}={sd:.4}"),
                }
            })
            .collect::<Vec<_>>().join(", ")));
    if !config.steps.unused_entries().is_empty() {
        out.say(format_args!(
            "  unused proposal scales (left unread under this selection): [{}]",
            config.steps.unused_entries().join(", ")
        ));
    }

    // One `Reporter` hands out a per-chain `Task` rendered as a coordinated
    // stack. The Reporter honors --progress (Pretty=bars, Plain=throttled
    // `chain N pos/len ll=… acc=…%` log lines, None=silent), so the callback
    // no longer branches on mode.
    let reporter = crate::out::progress::Reporter::new();
    let bars: Vec<crate::out::progress::Task> = (0..n_chains)
        .map(|chain_id| reporter.task(n_steps as u64, format!("chain {}", ChainIndex(chain_id)), "it")
            .starting_at(resume_states[chain_id].as_ref().map_or(0, |s| s.completed_steps as u64))
            .recording(out.events(), chain_id))
        .collect();

    let t0 = std::time::Instant::now();

    // Run chains in parallel. Each chain yields `Ok(Some(result))`, or
    // `Ok(None)` when its init-eval surfaces a `PFDegenerate` bail
    // — skipped with a BadInit diagnostic and omitted from downstream
    // R̂/ESS/MAP aggregation, surviving chains continue ("skip + continue",
    // so a 6-chain run with one bound-pathological start still
    // gives 5 chains of inference). An `Err` aborts the whole fit rather
    // than reporting a degenerate posterior — no further chain starts after
    // the first such error. At most one chain per worker, so a started chain
    // is never displaced by another (`chain_fanout`).
    let results: Vec<(usize, PMMHResult)> =
        super::chain_fanout::try_run_chains(n_chains, |chain_id| -> Result<Option<(usize, PMMHResult)>, String> {
            let chain_seed = crate::util::derive_chain_seed(seed, chain_id);
            // The start this chain runs from — the draw, or a redraw
            // the init-eval guard below accepted after refusing earlier ones.
            let mut start_vec = chain_vecs[chain_id].clone();

            // Init-eval guard. Run a single PF at the chain's
            // starting θ to verify it isn't in the PF-degenerate
            // region (R₀ ≈ 50, σ at the upper bound, etc.). On
            // Err(PFDegenerate) push a BadInit diagnostic and skip
            // this chain. We only fire on the *first* eval — once
            // the chain is past init, PMMH's MH ratio handles
            // -∞ proposals via the existing reject path.
            //
            // Skip the guard on resume: the resumed θ already
            // passed init once; rerunning the eval would waste a
            // PF call and (if the chain had already diverged into
            // a degenerate region during sampling) spuriously
            // mark a working chain as bad.
            // A start where some prior has zero density cannot be repaired by
            // the MH ratio when every proposal is also outside that prior's
            // support (`-inf - -inf` is NaN, never accepted), and the
            // likelihood-only backstop below does not see it. Refuse
            // it here, naming the parameter, as PGAS does
            // (`SimError::NonFiniteChainStart`).
            if resume_states[chain_id].is_none() {
                start_prior_is_finite(config.layout.estimated(), &priors,
                                      config.layout.param_names(), start_vec.as_slice())
                    .map_err(|e| format!("chain {}: {}", ChainIndex(chain_id), e))?;
            }
            if resume_states[chain_id].is_none() && is_ode_mh {
                // ODE-MH init-eval guard: no PF, so the PFDegenerate skip arm
                // does not apply. Evaluate the
                // deterministic loglik once at the chain's start; a structural
                // error aborts the whole fit (as PMMH's structural arm does).
                // Any other outcome proceeds, since MH's
                // accept/reject handles an uninformative init: a start that
                // scores −∞ and a start whose evaluation stops with an error
                // that depends on the parameter values each get a warning.
                let obs_model = ode_obs_model.as_ref()
                    .expect("ode_obs_model built on the is_ode_mh path");
                match sim::inference::compute_ode_loglik(
                    &config.compiled, obs_model, &ode_obs_times, ode_dt,
                    start_vec.as_slice(), ode_burnin_dt,
                ) {
                    Err(e) if e.is_structural() => {
                        return Err(format!(
                            "chain {} init-eval failed with structural error: {}",
                            ChainIndex(chain_id), e));
                    }
                    Ok(ll) if !ll.is_finite() => {
                        // A −∞ init means the start θ predicts a trajectory
                        // that the observation model scores as impossible
                        // (e.g. an epidemic that goes extinct, zeroing the
                        // modelled incidence where the data is positive). The
                        // ODE likelihood is deterministic, so this is a fact
                        // about the start in parameter space, not a seed;
                        // reseeding would change the realized draws and hide
                        // the seed→draws relationship, so the run warns and
                        // leaves the fix to the user. `mh_accept` accepts a
                        // finite proposal from a −∞ state, so the chain can
                        // still move if a finite-likelihood region is within
                        // proposal reach; a persistent 0% acceptance means the
                        // start itself is the problem.
                        out.say(format_args!(
                            "  {w}: chain {} starts at a θ with \
                             -inf log-likelihood — the start predicts a trajectory that \
                             can't explain the data (e.g. an epidemic that goes extinct \
                             where the data has cases). The chain can only mix if a \
                             finite-likelihood region is reachable from there; if its \
                             acceptance rate stays 0%, propose a better start (a \
                             multi-start `init`, or adjust the start toward a θ that \
                             sustains the epidemic).",
                            ChainIndex(chain_id),
                            w = crate::out::paint::stderr().paint("warning", Style::Warn)));
                    }
                    Err(e) => {
                        // An error that depends on the parameter values: the
                        // chain's evaluator scores this start −∞ (`eval_loglik`
                        // below), so the chain starts as it does from a start
                        // the data rule out. Say why the start has no value.
                        out.say(format_args!(
                            "  {w}: chain {}: the log-likelihood could not be evaluated at its start \
                             ({}): {}. The chain starts from -inf and moves only if a proposal \
                             reaches values where the evaluation runs.",
                            ChainIndex(chain_id),
                            start_values(config.layout.estimated(), start_vec.as_slice()), e,
                            w = crate::out::paint::stderr().paint("warning", Style::Warn)));
                    }
                    Ok(_) => {
                        // A finite start: MH proceeds via the standard
                        // accept/reject path.
                    }
                }
            } else if resume_states[chain_id].is_none() {
                let guarded = guard_start(
                    &config, estimate, starts, n_chains, chain_id, seed, n_particles,
                    chain_vecs[chain_id].clone(),
                )?;
                for r in &guarded.refused {
                    out.say(format_args!(
                        "  chain {}: start {} of {} refused by the filter ({}); drawing another",
                        ChainIndex(chain_id), r.attempt + 1, super::chain_starts::MAX_START_ATTEMPTS,
                        r.reason));
                }
                retry_rejected.lock().unwrap().extend(guarded.refused);
                if let Some(cs) = guarded.redrawn {
                    retry_accepted.lock().unwrap()[chain_id] = Some(cs);
                }
                start_vec = guarded.start;
                let attempt = guarded.attempts - 1;
                match guarded.first_eval {
                    Err(e @ sim::error::SimError::PFDegenerate { .. }) => {
                        // Unconditionally. A chain refused on its only
                        // attempt — the whole of the point rules, which do not
                        // redraw — is as refused as one refused after three,
                        // and this is the only channel by which
                        // `chain_starts.tsv` learns the chain never ran.
                        retry_refused.lock().unwrap().push(chain_id);
                        // A statistically-degenerate init (ESS collapse / all
                        // particles dead) is skipped with a BadInit diagnostic;
                        // the surviving chains continue. (PFIterationBudget is a
                        // deterministic compute-budget bail → structural/fatal,
                        // handled by the structural arm.)
                        let tried = if attempt > 0 {
                            format!("none of {} starts drawn under `starts = {}` could be \
                                     scored by the filter; the last: ",
                                attempt + 1, starts.rule.spelled())
                        } else if matches!(
                            starts.rule,
                            super::starts::ChainStarts::Spread(super::starts::Spread::FromTable { .. })
                        ) {
                            format!("from_table row {chain_id}: ")
                        } else {
                            String::new()
                        };
                        let reason = match &e {
                            // Not its `elapsed_s`: the reason lands in `chain_starts.tsv` and
                            // `diagnostics.json`, whose bytes are the result, not the execution.
                            sim::error::SimError::PFDegenerate { kind, obs_window, .. } =>
                                format!("{}{:?} at obs_window={}",
                                    tried, kind, obs_window),
                            _ => unreachable!(),
                        };
                        let params: std::collections::BTreeMap<String, f64> =
                            config.layout.estimated().iter()
                                .map(|spec| (
                                    spec.name.clone(),
                                    start_vec.as_slice()[spec.index],
                                ))
                                .collect();
                        // A PF degeneracy, not a swarm that lost support at
                        // a named measurement: nothing re-scored an observation
                        // here, so there is no `StreamAttempt` to carry.
                        collector.push(DiagnosticKind::BadInit {
                            // The chain's number, as the stderr line below and
                            // every other artifact name it.
                            chain_id, params, reason: reason.clone(),
                            attempts: Vec::new(),
                        });
                        out.say(format_args!("  chain {}: {} — {}",
                            ChainIndex(chain_id),
                            crate::out::paint::stderr().paint("✗ BadInit", Style::Err), reason));
                        // The bar is cleared in the post-loop finish; the skip
                        // is already loud on stderr above.
                        return Ok(None);
                    }
                    Err(other) if other.is_structural() => {
                        // The model or its configuration cannot run
                        // (`SimError::is_structural`): every chain would hit
                        // it, so abort the whole fit (a structural error
                        // must not be hidden as a ruled-out θ).
                        // `try_run_chains` stops dispatching.
                        return Err(format!(
                            "chain {} init-eval failed with structural error: {}",
                            ChainIndex(chain_id), other));
                    }
                    Err(other) => {
                        // Any other error was raised at this start's values.
                        // It ends the fit too, reported with the start.
                        return Err(format!(
                            "chain {} init-eval failed at its start ({}): {}",
                            ChainIndex(chain_id),
                            start_values(config.layout.estimated(), start_vec.as_slice()), other));
                    }
                    Ok(()) => {
                        // Finite (or even -inf-but-not-degenerate)
                        // initial loglik — PMMH proceeds to sampling.
                    }
                }
            }

            let pmmh_config = PMMHConfig {
                n_steps,
                n_particles,
                dt,
                proposal_sd: proposal_sd.clone(),
                adapt,
                adapt_start,
                // Warm-up is the discarded prefix: adaptation runs over the
                // burn-in and the kernel is frozen for the draws the fit
                // keeps. This is the Stan arrangement, and it is a policy of
                // this driver rather than a fact about the sampler, which
                // takes the boundary as its own `adapt_stop`. There is no
                // separate configuration key and so no separate run-identity
                // input: the boundary moves only when `burn_in` does, and
                // `burn_in` is part of a method's identity payload.
                //
                // How much of a run this freezes is therefore set by
                // `burn_in`, whose default is `DEFAULT_BURN_IN` while config
                // validation requires `burn_in < iterations`. A method that
                // leaves it unset and asks for one iteration more than
                // `DEFAULT_BURN_IN` adapts over all but one and freezes for
                // one; at four times the default it freezes three quarters
                // of the run. Whether the default is the right warm-up length
                // is a separate question from whether adaptation should stop.
                adapt_stop: burn_in,
                thin,
                burn_in,
            };

            // Build the loglik evaluator closure for this chain. Both branches
            // return the inference convention (Ok(−∞) for a failed evaluation
            // the MH step rejects, Err for a structural error). For ODE-MH
            // this is the deterministic `compute_ode_loglik` (the seed is
            // unused — the ODE skeleton is deterministic); otherwise the
            // bootstrap-PF `run_quick_pfilter`. Boxed (lifetime-bounded,
            // `+ '_`) so the two closure types unify into one binding while
            // still borrowing local state.
            let eval_loglik: Box<dyn Fn(&[f64], u64) -> Result<f64, sim::error::SimError> + '_> =
                if is_ode_mh {
                    Box::new(|params: &[f64], _seed: u64| -> Result<f64, sim::error::SimError> {
                        let obs_model = ode_obs_model.as_ref()
                            .expect("ode_obs_model built on the is_ode_mh path");
                        match sim::inference::compute_ode_loglik(
                            &config.compiled, obs_model, &ode_obs_times, ode_dt, params, ode_burnin_dt,
                        ) {
                            Ok(ll) => Ok(ll),
                            Err(e) if e.is_structural() => Err(e),
                            Err(_) => Ok(f64::NEG_INFINITY),
                        }
                    })
                } else {
                    Box::new(|params: &[f64], pf_seed: u64| -> Result<f64, sim::error::SimError> {
                        runner::run_quick_pfilter(&config, params, n_particles, pf_seed)
                    })
                };

            let task = &bars[chain_id];
            let accepted_count = AtomicUsize::new(0);

            // Streaming trace: use TraceWriter with append mode when resuming
            let trace_name = format!("{}/trace.tsv", ChainIndex(chain_id).dir_name());
            let is_resuming = resume_states[chain_id].is_some();
            let param_names: Vec<String> = config.layout.estimated().iter()
                .map(|s| s.name.clone()).collect();
            let trace_writer = super::trace_writer::TraceWriter::new(
                files, &trace_name, "step", "log_likelihood", &["accepted"],
                &param_names, is_resuming,
            );

            let progress_cb = |step: usize, loglik: f64, accepted: bool, params: &[f64]| {
                if accepted { accepted_count.fetch_add(1, Ordering::Relaxed); }
                let acc = accepted_count.load(Ordering::Relaxed) as f64 / (step + 1) as f64;

                // Stream trace row to disk. Warm-up (step < burn_in) rows are
                // emitted every step for live burn-in observability (a tailing
                // watcher sees the chain moving during warm-up); the sampling
                // phase keeps its burn-in/thin cadence. The
                // posterior filters warm-up back out: `draws.tsv` on `step >=
                // burn_in` (below), and R̂/ESS/acceptance/MAP off the in-memory
                // post-burn-in `steps` (never this raw trace).
                let is_warmup = step < burn_in;
                let is_sampling_draw =
                    step >= burn_in && (step - burn_in).is_multiple_of(thin);
                if is_warmup || is_sampling_draw {
                    let env = sim::inference::hierarchical::NamedParams {
                        names: config.layout.param_names(),
                        values: params,
                    };
                    let prior_pts = param_plan.prior_points_from_model(params);
                    let log_prior: f64 = prior_pts
                        .iter()
                        .zip(priors.iter())
                        .map(|(pt, prior)| prior.log_density_env(pt, &env))
                        .sum();
                    let log_posterior = loglik + log_prior;
                    let accepted_str = if accepted { "1" } else { "0" };
                    let param_vals: Vec<f64> = config.layout.estimated().iter()
                        .map(|s| params[s.index]).collect();
                    trace_writer.write_row(
                        step, loglik, log_posterior,
                        &[accepted_str], &param_vals,
                    );
                }

                // Passive bar tick. The callback fires once per step in order,
                // so `inc(1)` tracks position = step+1 exactly. `Task` handles
                // Pretty (redraw) / Plain (throttled `chain N pos/len ll=… acc=…%`
                // line) / None (no-op) — no mode branching here.
                task.set(crate::out::progress::mcmc(loglik, loglik_kind, acc));
                task.inc(1);

                // And to the run's heartbeat, whose step is one MCMC
                // iteration and whose phase reads `burn_in` off the same
                // boundary this callback does. A monotonic `fetch_max` across
                // the parallel chains — a cheap atomic, no I/O on the step
                // path, so it cannot touch a fit number.
                heartbeat.bump(step as u64);
                super::stop_if_refused(out);
            };

            // A structural error from the sampling likelihood aborts the fit
            // (config/model can't run); any other failure reaches `run_pmmh`
            // as `Ok(−∞)` and is a rejected proposal, so `run_pmmh` `Err`s
            // only on a structural error.
            let result = run_pmmh(
                param_plan, &priors, start_vec.as_slice(),
                config.layout.param_names(),
                &pmmh_config, eval_loglik.as_ref(), chain_seed,
                Some(&progress_cb), resume_states[chain_id].clone(), config_hash.clone(),
            ).map_err(|e| format!("chain {} failed with structural error: {}", ChainIndex(chain_id), e))?;

            // Final metric (MAP ll + acceptance) on the bar; the driver clears
            // it after the fan-out (`Task::finish` consumes, so it can't run
            // on the borrowed Task here). The `acceptance rates:` report below
            // carries the per-chain summary.
            task.set(crate::out::progress::mcmc(result.map_loglik, loglik_kind, result.acceptance_rate));
            // Said now, by the same predicate that pushes the finding after the
            // join, so a line here is exactly a floor finding at the end.
            if let Some(DiagnosticKind::ScaleAtFloor { steps_at_floor, warmup_steps, .. }) =
                scale_at_floor(chain_id, &result)
            {
                task.live_line(&format!(
                    "  chain {}: proposal scale at its floor for {steps_at_floor} of {warmup_steps} \
                     warm-up steps (details at the end)", ChainIndex(chain_id)));
            }

            // Save resume state for future --resume
            super::resumed_chain::write_resume_state(files, ChainIndex(chain_id), &result.resume_state)
                .map_err(|e| format!("chain {}: {e}", ChainIndex(chain_id)))?;

            Ok(Some((chain_id, result)))
        })?
        .into_iter()
        .flatten()
        .collect();

    // Clear all chain bars now that the parallel phase is done (`Task::finish`
    // consumes, so it can't run on the per-chain borrow inside the loop). The
    // `acceptance rates:` report below carries the per-chain summary.
    for t in bars { t.finish(); }

    // The sidecar records every start a retry rejected, and the start each
    // chain actually ran from. Always rewritten, not only when a retry
    // rejected something — a chain refused at its only start leaves
    // `rejected` empty, and the pre-run file would otherwise stand, saying
    // `accepted` for a chain that never ran.
    let drawn = drawn.with_retry_outcome(
        retry_accepted.into_inner().unwrap(),
        retry_rejected.into_inner().unwrap(),
        retry_refused.into_inner().unwrap(),
    );
    super::runner::record_chain_starts(out, files, &config, &drawn);

    // Skip + continue: surface "ran K of N chains" so the user knows
    // downstream R̂/ESS exclude skipped chains. This line is what tells a
    // user that bad inits were skipped rather than silently dropped.
    let n_good_chains = results.len();
    if n_good_chains < n_chains {
        out.say(format_args!("\n{} \
                   ({} skipped via BadInit; see diagnostics below)",
            crate::out::paint::stderr().paint(&format!("ran {n_good_chains} of {n_chains} chains"), Style::Warn),
            n_chains - n_good_chains));
    }

    let elapsed = t0.elapsed();

    // Traces already written by streaming callback — no post-hoc write needed.

    // What each chain's warm-up did, recorded beside the draws so the
    // condition a stuck chain leaves is readable without its stderr.
    let warmup = chain_warmups(&results, adapt, resume, base_warmup);
    let plan = SamplingPlan {
        n_chains, n_steps, n_particles, burn_in, thin, adapt, series_len,
        proposal_sd: active_names.iter().zip(&proposal_sd)
            .map(|(name, &sd)| (name.clone(), sd))
            .collect(),
    };
    // The steps each chain that ran took in this call: a resumed chain starts
    // where its base stopped, and a refused chain ran none.
    let steps_run: Vec<usize> = results.iter()
        .map(|(chain_id, _)| {
            // `fit run` refuses a base already at or past `n_steps` before the claim.
            n_steps.saturating_sub(resume_states[*chain_id].as_ref().map_or(0, |s| s.completed_steps))
        })
        .collect();
    let cost = sampling_cost(elapsed.as_secs_f64(), &steps_run);

    // The step each resumed chain began this call at: its base's completed
    // steps. The rows below it in `chain_N/trace.tsv` are the base's.
    let boundary: Vec<usize> = resume_states.iter()
        .map(|s| s.as_ref().map_or(0, |s| s.completed_steps))
        .collect();
    // A resumed chain's retained draws from its base, read back from the
    // leaf's own trace (`resumed_chain`), so R̂ and ESS are over the whole
    // chain the leaf holds rather than the steps this call ran.
    let param_names: Vec<String> = config.layout.estimated().iter().map(|s| s.name.clone()).collect();
    let inherited: Vec<Option<super::resumed_chain::InheritedDraws>> = results.iter()
        .map(|(chain_id, _)| -> Result<_, String> {
            if resume_states[*chain_id].is_none() {
                return Ok(None);
            }
            super::resumed_chain::inherited_draws(
                &ChainIndex(*chain_id).dir_in(files.folder()).join("trace.tsv"),
                "step", boundary[*chain_id], burn_in, thin, &param_names,
            ).map(Some)
        })
        .collect::<Result<_, String>>()?;

    // Compute diagnostics
    let diagnostics = compute_diagnostics(&results, &inherited, config.layout.estimated());

    // Report. PMMH's θ-move is random-walk MH, so its band is the random-walk
    // one — taken from `AcceptanceKernel` rather than spelled here, so the
    // coloring, the finding and the message a user reads cannot disagree about
    // where the band starts.
    let kernel = THETA_MOVE_KERNEL;
    // A chain whose retained draws are one parameter vector accepted
    // no proposal after burn-in. Said once, as its own finding, in place of
    // its acceptance finding: the frozen finding states the stronger fact.
    for ((chain_id, r), base) in results.iter().zip(&inherited) {
        if diagnostics.is_frozen(*chain_id) {
            out.finding(DiagnosticKind::ChainFrozen {
                chain_id: *chain_id,
                n_draws: base.as_ref().map_or(0, |b| b.index.len()) + r.steps.len(),
                burn_in,
                n_steps: n_steps.saturating_sub(burn_in),
                sampler: FrozenSampler::RandomWalk,
            });
        }
    }
    // The table — each chain's rate, and the scale its draws were proposed
    // under with its warm-up's floor count — is drawn at the end of the run
    // from the recorded rates (`report::render::acceptance_table`).
    for (chain_id, result) in &results {
        if diagnostics.is_frozen(*chain_id) {
            continue;
        }
        if let Some(d) = sim::inference::diagnostic::acceptance_diagnostic(
            Some(*chain_id), result.acceptance_rate, None, kernel)
        {
            out.finding(d);
        }
    }

    // As in pgas: a point start makes the between-chain statistic
    // uninformative, `fit summary` reports it as not assessed, and this
    // block says the same rather than a number the summary declines.
    let withheld = (n_chains > 1 && starts.rule.is_point()).then(|| {
        score::convergence::ConvergenceError::PointStart {
            n_chains, starts: starts.rule.spelled(),
        }
    });
    if n_chains > 1 {
        // The table is drawn at the end of the run, from the summary written
        // below (`report::render::rhat_run_table`).
        for kind in diagnostics.rhat_findings(score::convergence::RHAT_REPORT_THRESHOLD, withheld.as_ref()) {
            out.finding(kind);
        }
    }

    // Each chain's mean log-likelihood against the other
    // chains', computed once here from the traces the chains have closed,
    // over each chain's retained draws, and recorded in the summary for every
    // reader. A chain that differs beyond its Monte Carlo error is a finding.
    let chain_logliks = super::chain_diagnostics::recorded_chain_loglik_agreement(
        files.folder(),
        loglik_kind,
        results.iter().zip(&inherited).map(|((c, r), base)| {
            (ChainIndex(*c), base.as_ref().map_or(0, |b| b.index.len()) + r.steps.len())
        }),
    );
    for kind in chain_logliks.iter().flat_map(|a| a.findings()) {
        out.finding(kind);
    }

    // What each chain's warm-up says about its draws, after the chains join
    // and in chain order. Judged here from the chain's result, not inside the
    // sampler, so the finding can be recorded and printed once.
    if adapt {
        for (chain_id, r) in &results {
            if let Some(kind) = scale_at_floor(*chain_id, r).or_else(|| scale_far_from_optimum(*chain_id, r)) {
                out.finding(kind);
            }
        }
    }

    // All chains skipped via BadInit — no MAP to report. Bail with a
    // clear error rather than panicking on .unwrap() of an empty results vec.
    if results.is_empty() {
        // The reason and the remedies come from the one string the PGAS and
        // IF2 all-chains-refused errors also carry.
        return Err(format!(
            "pmmh method `{}`: all {} chains failed init-eval with \
             PFDegenerate — the particle filter could not score any chain's \
             starting parameters. See `diagnostics.json` for the per-chain \
             BadInit entries and `chain_starts.tsv` for the starts they name. \
             {}",
            method_name, n_chains,
            crate::fit::chain_starts::UNSCOREABLE_START_ADVICE));
    }

    // Whole-fit backstop: every surviving (non-skipped) chain reached no
    // finite log-likelihood anchor. Each individual `-inf` is a failed or
    // ruled-out evaluation that the MH step rejects, which is not a
    // structural error, but with no finite anchor anywhere the chain does
    // not move (`-inf - (-inf) = NaN`, never accepted) and the run would
    // otherwise write a degenerate posterior (acceptance 0, MAP loglik
    // `-inf`) and exit 0. An init `-inf` is the special case where the
    // chain is in that state from step 0, so this one check covers it too.
    // Fires only when not one chain is finite: a mixed run
    // where some inits are ruled out but at least one chain reached a
    // finite loglik still succeeds (that chain sets a finite MAP → the
    // predicate is false → no fire).
    if results.iter().all(|(_, r)| sim::inference::no_finite_anchor(r.map_loglik)) {
        out.finding(DiagnosticKind::InitialLoglikInfinite);
        return Err(format!(
            "pmmh method `{}`: all {} surviving chain(s) reached no finite \
             log-likelihood anchor — every evaluated θ scored -inf, so the \
             MH chain never moves (-inf - (-inf) = NaN, never accepted) and \
             the posterior is degenerate. Most often the starting values sit \
             in an impossible region — an MH chain cannot escape a -inf init — \
             so check those first (try `--starts lhs`, or `starts = \"lhs\"` \
             under `[method]`, or a different start); less often the data are \
             impossible under this model, or a recoverable \
             error fires at every θ. Also check the observation model \
             and parameter bounds; run with --verbosity debug for per-substep \
             diagnostics.",
            method_name, results.len()));
    }

    // Find MAP across surviving chains
    let (map_chain, map_result) = results.iter()
        .max_by(|a, b| a.1.map_log_posterior.total_cmp(&b.1.map_log_posterior))
        .unwrap();

    // Write summary JSON. Deterministic mh-ODE shares this runner but writes its
    // own `mh_summary.json`, not `pmmh_summary.json`.
    let algo = if is_ode_mh {
        crate::run_meta::FitAlgorithm::Mh
    } else {
        crate::run_meta::FitAlgorithm::Pmmh
    };
    // Report per-chain out-of-box rejections beside acceptance rates when a
    // selected map targets a boxed parameter or any rejection occurred (§5.2).
    let total_oob: usize = results.iter().map(|(_, r)| r.n_out_of_box_rejections).sum();
    if total_oob > 0 || param_plan.has_boxed_joint_target() {
        let per_chain: Vec<String> = results
            .iter()
            .map(|(c, r)| {
                let pct = if r.n_steps > 0 {
                    100.0 * r.n_out_of_box_rejections as f64 / r.n_steps as f64
                } else {
                    0.0
                };
                format!("chain {}={} ({pct:.1}%)", ChainIndex(*c), r.n_out_of_box_rejections)
            })
            .collect();
        out.say(format_args!("  out-of-box rejections: {}", per_chain.join(", ")));
    }

    write_summary(
        files, &results, &config, &diagnostics, withheld.as_ref(), chain_logliks.as_ref(),
        algo, &warmup, &plan, &method.reparameterizations, &reparam_validation, &preflight_params,
    )?;
    // The cost is wall time, a property of this execution rather than of the
    // result: it goes to the execution record (`fit::execution`), outside the
    // leaf's manifest.
    out.record_sampling(super::execution::Sampling::PerEvaluation(cost));

    // Write fit_state.toml
    let mut start_values = std::collections::BTreeMap::new();
    for spec in config.layout.estimated().iter() {
        start_values.insert(spec.name.clone(), map_result.map_params[spec.index]);
    }
    // Include fixed params too
    for (name, val) in config.layout.fixed_named() {
        start_values.insert(name.to_string(), val);
    }

    // Post-fit Richardson dt-convergence check at the MAP — only on the
    // deterministic ODE-MH path. Re-evaluates `compute_ode_loglik(θ̂; dt)`
    // (the same likelihood the chain scored) on a dt-halving ladder and warns
    // when the MAP is discretization-dependent. PMMH passes `dt_check_opt = None`
    // (its dt-check is the PF-based one wired on the IF2 path). Reuses the
    // obs_model / obs_times / dt built once for the ODE-MH chain evals.
    let dt_check_result = match (is_ode_mh, &dt_check_opt) {
        (true, Some(cfg)) => {
            let obs_model = ode_obs_model.as_deref()
                .expect("ode_obs_model built on the is_ode_mh path");
            let result = super::dt_check::run_richardson_ladder_ode(
                config.compiled.as_ref(),
                obs_model,
                &ode_obs_times,
                &map_result.map_params,
                ode_dt,
                cfg,
            )?;
            super::dt_check::print_terminal_report(out, &result);
            if matches!(result.verdict, super::dt_check::DtCheckVerdict::Skipped) {
                None
            } else {
                Some(result)
            }
        }
        _ => None,
    };

    let state = FitState {
        method: method_name.to_string(),
        seed,
        input_hash: None,
        camdl_version: Some(crate::version::VERSION_SHORT.into()),
        best_loglik: map_result.map_loglik,
        initial_loglik: ll_mean,
        best_chain: ChainIndex(*map_chain),
        n_chains,
        // Surface "ran K of N chains" through fit_state so
        // downstream consumers (fit_summary, the book chapters) can
        // print "ran K of N chains" without inferring it from
        // missing chain dirs.
        n_good_chains: if n_good_chains < n_chains { Some(n_good_chains) } else { None },
        start_values,
        // A filter's marginal for PMMH, the ODE skeleton's for `mh`.
        loglik_type: Some(loglik_kind),
        acceptance_rate: Some(map_result.acceptance_rate),
        // Bayesian methods don't produce an IF2-style Â table.
        tail_chain_agreement: std::collections::BTreeMap::new(),
        initial_state_params: Vec::new(),
        chain_logliks: Vec::new(),
        chain_eval_logliks: Vec::new(),
        chain_eval_ids: Vec::new(),
        chain_eval_ses: Vec::new(),
        // Bayesian path — compound gate doesn't apply to PMMH.
        resolved_gate: None,
        resolved_loglik_eval: None,
        // The rule that supplied the starts, as `chain_starts.tsv`'s header
        // spells it, and its kind — what `fit summary` reads to say whether R̂
        // was assessable.
        chain_init_source: Some(drawn.rule.spelled()),
        chain_starts_kind: Some(drawn.rule.kind()),
        chain_origins: drawn.origins(),
        chain_parent_chains: drawn.parent_chains(),
        root_fit_id: drawn.root_fit_id.clone(),
        starts_ancestry: Some(drawn.ancestry),
        from_fit_source_logliks: drawn
            .from_fit_info
            .as_ref()
            .map(|i| i.selected_logliks.clone())
            .unwrap_or_default(),
        from_fit_source_ses: drawn
            .from_fit_info
            .as_ref()
            .map(|i| i.selected_ses.clone())
            .unwrap_or_default(),
        // Deterministic ODE dt-check at the MAP (above); `None` on the PMMH
        // path (the PF dt-check is wired on the IF2 path).
        dt_check: dt_check_result,
        // The preflight's measured spread, with the particle and pair
        // counts it was measured at. Without this the one number that explains
        // a stuck pseudo-marginal chain exists only in the run's stderr.
        pf_noise: pf_noise_check,
        optimizer_convergence: None,
        chain_loglik_agreement: None,
    };
    state.save(files)?;

    // Write draws.tsv: complete-M posterior draws (all params, estimated + fixed)
    // Reads the per-chain trace.tsv files (which also carry warm-up rows),
    // keeps only the post-burn-in tail (`step >= burn_in`), and adds fixed
    // parameter columns.
    {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(
            files.create("draws.tsv").map_err(|e| format!("cannot create draws.tsv: {e}"))?
        );

        // Header: estimated params + fixed params
        let est_names: Vec<String> = config.layout.estimated().iter()
            .map(|s| s.name.clone()).collect();
        let fixed_pairs = config.layout.fixed_named();
        let fixed_names: Vec<String> = fixed_pairs.iter()
            .map(|(n, _)| (*n).to_string())
            .collect();
        let mut all_names = est_names.clone();
        all_names.extend(fixed_names.iter().cloned());
        // Leading `chain` `draw` key columns (the shared draws loader strips
        // them, so readers see param-only rows). PMMH/MH save no latent path,
        // so their fits are `NotSaved` (not forkable) and
        // `draw` is just a within-chain row index — no trajectory to join.
        writeln!(f, "chain\tdraw\t{}", all_names.join("\t")).unwrap();

        let fixed_vals: Vec<f64> = fixed_pairs.iter().map(|(_, v)| *v).collect();

        // Read each chain's trace.tsv and extract param columns
        let mut n_draws = 0usize;
        for chain in ChainIndex::all(n_chains) {
            let trace_path = chain.dir_in(files.folder()).join("trace.tsv");
            if let Ok(content) = std::fs::read_to_string(&trace_path) {
                let mut lines = content.lines();
                let header = lines.next().unwrap_or("");
                let cols: Vec<&str> = header.split('\t').collect();
                // Find column indices for estimated params
                let param_col_indices: Vec<usize> = est_names.iter().map(|name| {
                    cols.iter().position(|c| c == name).unwrap_or(usize::MAX)
                }).collect();
                // The trace carries warm-up rows too (`step < burn_in`, for
                // live burn-in observability); the posterior is the post-burn-in
                // tail, so filter on the `step` index here. R̂/ESS/MAP read the
                // in-memory post-burn-in `steps`, not this file, so this is the
                // one raw-trace consumer that must exclude warm-up.
                let step_col = cols.iter().position(|c| *c == "step")
                    .expect("PMMH trace.tsv must carry a `step` index column");

                let mut draw_idx = 0usize;
                for line in lines {
                    if line.trim().is_empty() { continue; }
                    let fields: Vec<&str> = line.split('\t').collect();
                    let step: usize = match fields.get(step_col).and_then(|s| s.parse().ok()) {
                        Some(s) => s,
                        None => { out.say("warning: trace.tsv row missing step index; skipping"); continue; }
                    };
                    if step < burn_in { continue; }  // warm-up: not a posterior draw
                    let mut vals: Vec<String> = param_col_indices.iter().map(|&col_idx| {
                        if col_idx < fields.len() {
                            fields[col_idx].to_string()
                        } else {
                            out.say(format_args!("warning: trace.tsv missing column at index {}", col_idx));
                            "NaN".to_string()
                        }
                    }).collect();
                    vals.extend(fixed_vals.iter().map(|v| format!("{:.17e}", v)));
                    // The chain's number, the same one its directory carries.
                    writeln!(f, "{}\t{}\t{}", chain, draw_idx, vals.join("\t")).unwrap();
                    draw_idx += 1;
                    n_draws += 1;
                }
            }
        }
        drop(f);
        out.say(format_args!("  draws.tsv: {} posterior samples (all {} params)", n_draws, all_names.len()));
    }

    // Persist the findings. The end of the run prints them once, merged,
    // with the cost of sampling and the highest-posterior draw after them
    // (`report::render`'s run-end view, from what is recorded here).
    super::write_diagnostics(&collector, files)?;

    Ok((
        warmup,
        if resume { boundary } else { Vec::new() },
        reparam_validation,
    ))
}

/// The `ScaleAtFloor` finding a chain's result raises: its scale sat at the
/// lower bound for some warm-up step. The one predicate both the live line and
/// the recorded finding are decided by.
pub(crate) fn scale_at_floor(chain: usize, r: &PMMHResult) -> Option<DiagnosticKind> {
    (r.steps_at_scale_floor > 0).then_some(DiagnosticKind::ScaleAtFloor {
        chain_id: chain,
        steps_at_floor: r.steps_at_scale_floor,
        warmup_steps: r.warmup_steps,
        target_accept: r.target_accept,
    })
}

/// The `ScaleFarFromOptimum` finding: the chain finished far from λ = 1
/// without reaching the floor. Never raised beside [`scale_at_floor`]'s, which
/// says the same thing more precisely.
fn scale_far_from_optimum(chain: usize, r: &PMMHResult) -> Option<DiagnosticKind> {
    (r.steps_at_scale_floor == 0 && sim::inference::pmmh::scale_is_far_from_optimum(r.final_scale))
        .then_some(DiagnosticKind::ScaleFarFromOptimum { chain_id: chain, final_scale: r.final_scale })
}

/// The initial PMMH / MH proposal SD in z of each active variable, in
/// `active_names` order: its `[method.proposal]` (or `[method.proposal.<map>]`)
/// entry as written, else the map's default MH step (`fit::steps::resolve_steps`).
pub(crate) fn build_proposal_sd_for_plan(
    config: &FitRunConfig,
    active_names: &[String],
) -> Result<Vec<f64>, String> {
    config
        .steps
        .proposal_sd_names(active_names)
        .unwrap_or_else(|| Err("internal error: a pmmh or mh run without its resolved proposal".into()))
}

/// R̂ / ESS over each chain's retained draws: a resumed chain's `inherited`
/// rows from its base (parallel to `results`, in `estimated_params` order),
/// then the draws this call kept.
fn compute_diagnostics(
    results: &[(usize, PMMHResult)],
    inherited: &[Option<super::resumed_chain::InheritedDraws>],
    estimated_params: &[super::layout::EstimatedSpec],
) -> MethodConvergence {
    let chain_ids: Vec<ChainIndex> = results.iter().map(|(c, _)| ChainIndex(*c)).collect();
    MethodConvergence::compute(&chain_ids, estimated_params.iter().enumerate().map(|(p, spec)| {
        let chains: Vec<Vec<f64>> = results.iter().zip(inherited)
            .map(|((_, r), base)| {
                base.iter().flat_map(|b| b.column(p))
                    .chain(r.steps.iter().map(|s| s.params[spec.index]))
                    .collect()
            })
            .collect();
        (spec.name.clone(), chains)
    }))
}


/// Each chain's warm-up record, in chain order; empty when `adapt = false`.
///
/// A resumed chain's record continues its base's
/// ([`ChainWarmup::continued_from`]). A resumed chain whose base carries no
/// record (written before it existed) gets none: its own call saw only the
/// tail of the warm-up, and reporting that as the whole would understate it.
fn chain_warmups(
    results: &[(usize, PMMHResult)],
    adapt: bool,
    resumed: bool,
    base: &[ChainWarmup],
) -> Vec<ChainWarmup> {
    if !adapt {
        return Vec::new();
    }
    results.iter()
        .filter_map(|(chain, r)| {
            let this_call = ChainWarmup {
                chain: *chain,
                warmup_steps: r.warmup_steps,
                steps_at_scale_floor: r.steps_at_scale_floor,
                final_scale: r.final_scale,
                target_accept: r.target_accept,
            };
            if !resumed {
                return Some(this_call);
            }
            base.iter().find(|b| b.chain == *chain)
                .map(|b| ChainWarmup::continued_from(b, &this_call))
        })
        .collect()
}

/// The sampling cost of this call, which the completion line reports, from
/// the MCMC steps each chain that ran took in it (`steps_run`, one entry per
/// chain): one likelihood evaluation per step, summed over the chains, and
/// wall time per evaluation within one chain, the chains running in parallel.
///
/// The cost is this call's, not the chain's since its first step: a resumed
/// run counts the steps it added, since `wall_secs` is the time of this call
/// alone and a per-evaluation time needs both from the same call.
/// The start check and the MAP re-evaluations are not counted.
fn sampling_cost(wall_secs: f64, steps_run: &[usize]) -> SamplingCost {
    let evaluations: usize = steps_run.iter().sum();
    SamplingCost {
        sampling_seconds: wall_secs,
        evaluations,
        ms_per_evaluation: wall_secs * 1000.0 / evaluations as f64 * steps_run.len() as f64,
    }
}

#[allow(clippy::too_many_arguments)]
fn write_summary(
    files: &dyn super::output::RunWriter,
    results: &[(usize, PMMHResult)],
    config: &FitRunConfig,
    diagnostics: &MethodConvergence,
    withheld: Option<&score::convergence::ConvergenceError>,
    chain_logliks: Option<&super::chain_diagnostics::ChainLoglikAgreement>,
    algo: crate::run_meta::FitAlgorithm,
    warmup: &[ChainWarmup],
    plan: &SamplingPlan,
    reparameterizations: &[String],
    validation_stats: &[sim::inference::reparam::MapValidationStats],
    preflight_params: &std::collections::BTreeMap<String, f64>,
) -> Result<(), String> {
    let thin = plan.thin;
    let acceptance_rates: Vec<f64> = results.iter().map(|(_, r)| r.acceptance_rate).collect();
    let out_of_box_rejections: Vec<usize> = results.iter().map(|(_, r)| r.n_out_of_box_rejections).collect();

    let (map_chain, map_result) = results.iter()
        .max_by(|a, b| a.1.map_log_posterior.total_cmp(&b.1.map_log_posterior))
        .unwrap();

    let map_params: HashMap<String, f64> = config.layout.estimated().iter()
        .map(|spec| (spec.name.clone(), map_result.map_params[spec.index]))
        .collect();

    let mut summary = serde_json::json!({
        // The tag a consumer keys on to know which statistics the `rhat` and
        // `ess` keys below hold. `serde_json` writes a map in key order, so
        // it lands where the sort puts it rather than first.
        "schema": crate::run_meta::FIT_SUMMARY_SCHEMA,
        // `algo`, not the literal `"pmmh"`: deterministic mh-ODE shares this
        // runner and writes its own `mh_summary.json`, whose `method` must
        // say `mh`.
        "method": algo.as_str(),
        "n_chains": results.len(),
        "steps_per_chain": results.first().map(|(_, r)| r.n_steps).unwrap_or(0),
        "acceptance_rate": acceptance_rates,
        // The chain each rate belongs to: refused chains leave gaps, so a
        // position in `acceptance_rate` is not a chain number.
        "acceptance_chains": results.iter().map(|(c, _)| *c).collect::<Vec<usize>>(),
        "map_loglik": map_result.map_loglik,
        "map_chain": ChainIndex(*map_chain),
        "map_params": map_params,
        "preflight_params": preflight_params,
        // n_samples (kept) × thin = raw sampling iterations → ESS/iteration.
        "thin": thin,
        "warmup": warmup,
        "plan": plan,
    });
    if !reparameterizations.is_empty() {
        let obj = summary.as_object_mut().expect("json! built an object");
        obj.insert(
            "out_of_box_rejections".into(),
            serde_json::to_value(&out_of_box_rejections)
                .map_err(|e| format!("json error: {e}"))?,
        );
        obj.insert(
            "reparameterizations".into(),
            serde_json::to_value(reparameterizations)
                .map_err(|e| format!("json error: {e}"))?,
        );
        if !validation_stats.is_empty() {
            obj.insert(
                "reparameterization_validation".into(),
                serde_json::to_value(validation_stats)
                    .map_err(|e| format!("json error: {e}"))?,
            );
        }
    }
    // Every convergence key comes from one producer, so a statistic cannot be
    // live in this summary and silently absent from pgas's.
    summary.as_object_mut().expect("json! built an object")
        .extend(diagnostics.summary_fields(withheld));
    super::chain_diagnostics::insert_agreement(&mut summary, chain_logliks)?;

    let name = algo.summary_filename();
    let contents = serde_json::to_string_pretty(&summary)
        .map_err(|e| format!("json error: {}", e))?;
    files.put(&name, contents.as_bytes())
        .map_err(|e| format!("cannot write {name}: {e}"))
}

/// The run's closing stderr line: which method ran, how long it took, and how
/// many likelihood evaluations that was. This runner serves both
/// `pmmh` and `mh` + `ode`, so the method is `method_name`, never a literal,
/// and the evaluations are named by what computed them: a particle filter's
/// estimate for PMMH, the deterministic ODE marginal likelihood for `mh`.
/// The per-evaluation time is wall time per evaluation within one chain, the
/// chains running in parallel.
///
/// The leaf's path is not on this line: the `stored` milestone that closes the
/// run carries it.
pub(crate) fn completion_line(method_name: &str, is_ode_mh: bool, cost: &SamplingCost) -> String {
    let what = if is_ode_mh { "ODE likelihood evaluations" } else { "PF evaluations" };
    format!("{method_name} complete in {:.1}s ({} {what}, {:.1}ms/eval)",
        cost.sampling_seconds, cost.evaluations, cost.ms_per_evaluation)
}

/// The estimated parameters' values in the full parameter vector `start`, as
/// `name=value, …`, for a message about a chain's start.
fn start_values(specs: &[super::layout::EstimatedSpec], start: &[f64]) -> String {
    specs.iter().map(|spec| format!("{}={}", spec.name, start[spec.index])).collect::<Vec<_>>().join(", ")
}

/// `Err` naming every estimated parameter whose prior log-density is not
/// finite at `start` (a start outside the prior's support, or a hierarchical
/// prior whose arguments evaluate out of their domain there).
fn start_prior_is_finite(
    specs: &[super::layout::EstimatedSpec],
    priors: &[Prior],
    names: &[String],
    start: &[f64],
) -> Result<(), String> {
    let env = sim::inference::hierarchical::NamedParams { names, values: start };
    let bad: Vec<String> = specs.iter().zip(priors.iter())
        .filter_map(|(spec, prior)| {
            let z = spec.to_transformed(start[spec.index]);
            let lp = prior.log_density_env(&spec.prior_point(z), &env);
            (!lp.is_finite()).then(|| format!("'{}' = {}", spec.name, start[spec.index]))
        })
        .collect();
    if bad.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "the start has zero prior density (log prior -inf) at {}: an MH chain \
             started there cannot move. Give a start inside every prior's support, \
             or check the hierarchical prior arguments evaluated at this start.",
            bad.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// gh#909: an `mh` + `ode` run is named `mh`, and counts likelihood
    /// evaluations, not particle-filter ones: there is no filter on that
    /// path. The PMMH line is the negative control: it still says what it
    /// did.
    #[test]
    fn completion_line_names_the_method_and_its_evaluations() {
        let mh = completion_line("mh", true, &sampling_cost(0.3, &[3000]));
        assert!(mh.starts_with("mh complete in 0.3s"), "{mh}");
        assert!(!mh.contains("pmmh") && !mh.contains("PF"), "{mh}");
        assert!(mh.contains("3000 ODE likelihood evaluations"), "{mh}");

        let pmmh = completion_line("pmmh", false, &sampling_cost(2.0, &[500, 500]));
        assert!(pmmh.starts_with("pmmh complete in 2.0s"), "{pmmh}");
        assert!(pmmh.contains("1000 PF evaluations"), "{pmmh}");
        assert!(pmmh.ends_with("ms/eval)"), "the leaf's path is the `stored` line's: {pmmh}");
    }
    /// gh#1012: a resumed call costs the steps it ran, not the chain's length,
    /// and its time per evaluation divides this call's time by them.
    #[test]
    fn a_resumed_call_costs_the_steps_it_ran() {
        let cost = sampling_cost(1.0, &[500, 500, 500, 500]);
        assert_eq!(cost.evaluations, 2000);
        assert_eq!(cost.ms_per_evaluation, 2.0);
    }

    /// A hierarchical prior whose argument is out of its domain at the start
    /// (sigma = s_h with s_h = -1) has zero density there; the guard names the
    /// parameter. The same prior at s_h = 0.5 passes.
    #[test]
    fn start_with_zero_prior_density_is_refused() {
        use sim::inference::types::Transform;
        let expr = |j: &str| serde_json::from_str::<ir::expr::Expr>(j).unwrap();
        let hp = ir::parameter::HierarchicalPrior {
            kind: ir::parameter::HierarchicalKind::LogNormal,
            args: [("mu".to_string(), expr(r#"{"const": -2.0}"#)),
                   ("sigma".to_string(), expr(r#"{"param": "s_h"}"#))]
                .into_iter().collect(),
            pool_over: String::new(),
        };
        let priors = vec![Prior::from_hierarchical_ir(&hp)];
        let specs = vec![super::super::layout::EstimatedSpec {
            name: "gamma".into(), index: 0,
            transform: Transform::LowerBounded { lo: 0.0 },
            written_start: Some(0.15),
        }];
        let names = vec!["gamma".to_string(), "s_h".to_string()];
        let err = start_prior_is_finite(&specs, &priors, &names, &[0.15, -1.0])
            .expect_err("sigma = -1 gives zero density");
        assert!(err.contains("'gamma' = 0.15"), "{err}");
        assert!(start_prior_is_finite(&specs, &priors, &names, &[0.15, 0.5]).is_ok());
    }

    /// Proposal Test 15 (second half): changing the pre-run likelihood-noise
    /// check's number of evaluation pairs leaves every chain's sampled traces
    /// and combined `draws.tsv` byte-identical.
    #[test]
    fn pmmh_chain_samples_are_independent_of_preflight_noise_pairs() {
        let dir = tempfile::tempdir().unwrap();
        let obs_path = dir.path().join("obs.tsv");
        let obs: String = (1..=5).fold("time\tweekly_cases\n".to_string(), |s, w| s + &format!("{}\t{}\n", w * 7, 5 + w * 2));
        std::fs::write(&obs_path, obs).unwrap();

        let ir_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../ocaml/golden/seir_observations.ir.json");
        let toml = format!(
            "[model]\ncamdl = \"{}\"\n\
             [data.observations]\nweekly_cases = \"{}\"\n\
             [estimate]\nbeta = {{ bounds = [0.05, 0.5], prior = {{ flat = {{}} }} }}\n\
             [fixed]\nN0 = 1000\nI0 = 10\nsigma = 0.2\ngamma = 0.15\nrho = 0.5\nk = 5.0\np_detect = 0.5\n\
             [method]\nalgorithm = \"pmmh\"\nbackend = \"chain_binomial\"\n\
             chains = 2\nparticles = 20\niterations = 15\nburn_in = 5\nthin = 1\n\
             starts = \"uniform\"\n",
            ir_path.display(),
            obs_path.display(),
        );
        let cfg = super::super::config_v2::FitConfig::from_toml_str(&toml).unwrap();
        let method = cfg.inference.method.as_ref().unwrap();
        let mut active = indexmap::IndexMap::new();
        active.insert("beta".to_string(), super::super::steps::ResolvedProposal {
            sd: sim::inference::types::ZSd::new(0.15).unwrap(),
            from: super::super::steps::StepFrom::Written,
        });
        let steps = super::super::steps::ResolvedSteps::Proposal {
            active,
            unused: Vec::new(),
        };
        let starts = super::super::chain_starts::ResolvedStarts::bare(
            super::super::starts::ChainStarts::Spread(super::super::starts::Spread::Uniform),
        );

        let run_with = |label: &str, noise_pairs: usize| -> std::path::PathBuf {
            let out_dir = dir.path().join(label);
            std::fs::create_dir_all(&out_dir).unwrap();
            let writer = std::sync::Arc::new(super::super::output::DirWriter::new(&out_dir));
            let opts = PmmhMethodOpts::from_algorithm(&method.algorithm).unwrap();
            let hb = std::sync::Arc::new(io::HeartbeatGuard::inert());
            let mut out = crate::out::Out::new(true);
            let header = super::super::report::RunHeader {
                config: "test.toml".into(),
                method: "pmmh".into(),
                model: "seir_observations.ir.json".into(),
                estimate: vec!["beta".into()],
                fixed: Vec::new(),
                starts: "uniform".into(),
                output: out_dir.display().to_string(),
            };
            let log = crate::out::events::EventLog::create(&out_dir).unwrap();
            let _worker = out.begin_method(
                header, "pmmh", None, std::sync::Arc::clone(&hb),
                std::sync::Arc::clone(&writer) as std::sync::Arc<dyn super::super::output::RunWriter>,
                log,
            ).unwrap();
            run_method_with_noise_pairs(
                &cfg.problem, method, &steps, writer.as_ref(), opts, 42,
                true, None, "", &starts, &[], None, &hb, &mut out, noise_pairs,
            ).unwrap_or_else(|e| panic!("pmmh({noise_pairs}) failed: {e}"));
            let _ = out.end_method();
            let _ = out.close_events();
            out_dir
        };

        let a = run_with("pairs_4", 4);
        let b = run_with("pairs_20", 20);
        for rel in ["draws.tsv", "chain_0/trace.tsv", "chain_1/trace.tsv"] {
            assert_eq!(
                std::fs::read(a.join(rel)).unwrap(),
                std::fs::read(b.join(rel)).unwrap(),
                "{rel} changed when preflight noise_pairs changed from 4 to 20",
            );
        }
    }
}
