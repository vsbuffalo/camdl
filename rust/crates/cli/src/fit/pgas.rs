//! `camdl fit pgas` — PGAS posterior sampling.
//!
//! Runs PGAS Gibbs sampler chains, each alternating exact parameter
//! updates (θ | X) with conditional SMC trajectory updates (X | θ, y).
//! Outputs per-chain trace files, convergence diagnostics, and summary.

use crate::out::paint::Style;
use score::convergence::ChainIndex;
use crate::fit::state::FitState;
use crate::fit::loglik::LoglikType;
use crate::fit::runner::{FitRunConfig, MethodConvergence};
use sim::inference::{
    pmmh::Prior,
    prior::Density,
    pgas::{PGASConfig, ChainResumeState, run_pgas_with_plan, PGASSweep, PGASTrajectory, PgasEvent, RENEWAL_BINS},
    diagnostic::{DiagnosticKind, FrozenSampler},
};
use io::trajectories::{
    Granularity, PosteriorDraw, TrajColumnSpec, TrajManifest, write_trajectories_tsv,
};
use std::cell::RefCell;
use std::path::{Path, PathBuf};

/// One chain's representative `(θ, x)` draw for the cross-chain compatibility
/// matrix — the chain's parameter vector and the latent path it
/// held at the end of the final sweep. `None` for a chain that never sampled.
type ChainFinalDraw = Option<(Vec<f64>, PGASTrajectory)>;

/// Trace column names for `CSMCDiagnostics::renewal_by_bin`, one per
/// tenth of the substep series. The array type is `[&str; RENEWAL_BINS]`, so a
/// change to the bin count that this list does not follow is a compile error
/// rather than a silently mislabelled column.
const RENEWAL_BIN_COLUMNS: [&str; RENEWAL_BINS] = [
    "renewal_b0", "renewal_b1", "renewal_b2", "renewal_b3", "renewal_b4",
    "renewal_b5", "renewal_b6", "renewal_b7", "renewal_b8", "renewal_b9",
];

/// Trace column names for `CSMCDiagnostics::as_accept_by_bin` — the
/// ancestor-sampling acceptance rate over the same ten tenths of the substep
/// series as [`RENEWAL_BIN_COLUMNS`], so the two rows describe the same
/// substeps and `as_accept_b0` is read directly against `renewal_b0`.
const AS_ACCEPT_BIN_COLUMNS: [&str; RENEWAL_BINS] = [
    "as_accept_b0", "as_accept_b1", "as_accept_b2", "as_accept_b3", "as_accept_b4",
    "as_accept_b5", "as_accept_b6", "as_accept_b7", "as_accept_b8", "as_accept_b9",
];

// ── Which sweeps write a latent path ─────────────────────────────────────────
//
// A PGAS chain selects sweeps twice. A **posterior draw** is retained when
// `(sweep - burn_in)` is a multiple of `thin` (`sim/inference/pgas.rs`, the
// `sweeps.push` guard). A **latent path** is written for a subset of those same
// sweeps.
//
// Every downstream consumer of a saved path joins it to its draw on
// `(chain, sweep)` — forking a posterior state (`simulate --init-state fit`)
// and reading a `last_obs`-anchored `quantities {}` entry both do. So a path
// written on a sweep whose θ was not retained can never be used. The path-save
// rule is therefore expressed in retained draws, not in sweeps: one path every
// `draw_stride` retained draws. Every written path lands on a draw by
// construction, and `n_trajectories` is monotone — asking for more paths never
// yields fewer usable ones.

/// Whether the sweep at post-burn-in offset `k` writes a latent path.
///
/// The per-chain write site calls this, and so does the replay test; neither
/// carries its own copy, so the projected counts describe the run they
/// precede.
///
/// `draw_stride` is `None` when the method saves no path at all
/// (`n_trajectories == 0`, or no post-burn-in sweep) — an explicit "never",
/// not a sentinel stride.
///
/// `thin == 0` is not rejected by the config layer, and
/// `usize::is_multiple_of(0)` is true only for 0 — so a zero `thin` retains
/// only the sweep at `burn_in`, which is draw 0. Modelled here rather than
/// dividing by zero.
fn writes_path(k: usize, thin: usize, draw_stride: Option<usize>) -> bool {
    let Some(stride) = draw_stride else { return false };
    if !k.is_multiple_of(thin) {
        return false;
    }
    let draw_idx = if thin == 0 { 0 } else { k / thin };
    draw_idx.is_multiple_of(stride)
}

/// How many latent paths a PGAS method writes, and how many of them a consumer
/// can join to a posterior draw.
///
/// These are the projection for a **fresh** run over `[burn_in, n_sweeps)`, so
/// they can be reported before a sweep runs. A `--resume` run starts partway in
/// and writes fewer; the measured per-chain counts written into
/// `pgas_summary.json` (`trajectories.n_saved` / `.n_forkable`) are the ones to
/// read after the fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrajectoryStridePlan {
    /// Sweeps after burn-in: `n_sweeps - burn_in`.
    pub n_post_burnin: usize,
    /// Retained **draws** between saved paths — not sweeps. A stride of 3 means
    /// every third retained draw carries a latent path, so it is `3 * thin`
    /// sweeps apart. `None` when no path is saved at all.
    pub draw_stride: Option<usize>,
    /// Latent paths written to `chain_*/trajectories.tsv`.
    pub n_saved: usize,
    /// Posterior draws retained in `draws.tsv`.
    pub n_draws: usize,
    /// Written paths whose sweep is also a retained draw — the usable subset.
    /// Equal to `n_saved` by construction, since a path is only written on a
    /// retained draw. Kept as its own number so the artifact still reports
    /// both, and a regression that decouples them surfaces as a mismatch
    /// rather than as a silently smaller band.
    pub n_forkable: usize,
}

impl TrajectoryStridePlan {
    /// Resolve the path-save rule against the draw-retention rule for one
    /// PGAS method.
    pub fn resolve(
        n_sweeps: usize,
        burn_in: usize,
        n_trajectories: usize,
        thin: usize,
    ) -> Self {
        let n_post_burnin = n_sweeps.saturating_sub(burn_in);
        // `thin == 0` retains only the sweep at `burn_in` (see `writes_path`).
        let n_draws = match (n_post_burnin, thin) {
            (0, _) => 0,
            (_, 0) => 1,
            (n, t) => n.div_ceil(t),
        };
        // The stride is over draws, so `n_trajectories` is spread across the
        // draws the method keeps rather than across the sweeps it runs.
        let draw_stride = (n_trajectories > 0 && n_draws > 0)
            .then(|| (n_draws / n_trajectories).max(1));
        let n_saved = draw_stride.map_or(0, |s| n_draws.div_ceil(s));
        TrajectoryStridePlan {
            n_post_burnin,
            draw_stride,
            n_saved,
            n_draws,
            n_forkable: n_saved,
        }
    }
}

/// Per-chain saved-vs-forkable counts, measured from what each chain actually
/// wrote — not the projection [`TrajectoryStridePlan`] makes from the config.
///
/// The two differ when a chain resumes partway in, or when a draw's substep
/// record was incoherent and the adapter skipped it. This is the number that
/// goes into `pgas_summary.json`, so the artifact records what happened rather
/// than what was planned.
pub(crate) struct SavedPathCounts {
    /// Which chain each row describes, by the number that names its
    /// `chain_N/` directory (the convention
    /// [`CHAIN_NUMBERING`](super::cross_chain_compat::CHAIN_NUMBERING) states
    /// in the artifact). Recorded rather than left implicit in the row order: a
    /// chain refused at its start never reaches this list, so the rows are
    /// the survivors and their positions are not their ids.
    pub chain_id: Vec<ChainIndex>,
    /// Written paths, one entry per chain in `results` order.
    pub n_saved: Vec<usize>,
    /// Of those, the ones whose sweep is also a retained draw.
    pub n_forkable: Vec<usize>,
}

impl SavedPathCounts {
    /// `retained` is `(chain_id, the sweep indices that chain kept as posterior
    /// draws)`, one entry per surviving chain in `results` order;
    /// `saved_sweeps[chain_id]` are the sweep indices that chain wrote a latent
    /// path for. Both are recorded, never re-derived from `burn_in`/`thin`: a
    /// re-derivation can disagree with what the sampler actually kept.
    pub fn measure(
        retained: &[(usize, Vec<usize>)],
        saved_sweeps: &[Vec<usize>],
    ) -> Self {
        let mut chain_id = Vec::with_capacity(retained.len());
        let mut n_saved = Vec::with_capacity(retained.len());
        let mut n_forkable = Vec::with_capacity(retained.len());
        for (chain, retained_sweeps) in retained {
            let kept: std::collections::HashSet<usize> =
                retained_sweeps.iter().copied().collect();
            let saved = saved_sweeps.get(*chain).map(Vec::as_slice).unwrap_or(&[]);
            chain_id.push(ChainIndex(*chain));
            n_saved.push(saved.len());
            n_forkable.push(saved.iter().filter(|s| kept.contains(s)).count());
        }
        SavedPathCounts { chain_id, n_saved, n_forkable }
    }
}

/// Per-method knobs extracted from a `Algorithm::PGAS { ... }` variant by
/// the `camdl fit run` dispatcher and passed verbatim into `run_method`.
/// Mirrors every PGAS field in `Algorithm::PGAS` plus burn_in/thin defaults.
#[derive(Debug)]
pub struct PgasMethodOpts {
    pub n_chains: usize,
    pub n_particles: usize,
    pub n_sweeps: usize,
    pub burn_in: usize,
    pub thin: usize,
    pub max_tree_depth: usize,
    pub trajectory_warmup: usize,
    pub csmc_sweeps_per_nuts: usize,
    pub n_trajectories: usize,
    pub dense_mass: bool,
    pub use_nuts: bool,
    /// Run the ancestor-sampling move (`ancestor_sampling = false` /
    /// `--no-ancestor-sampling` disables it — plain particle Gibbs, a
    /// diagnostic control). Identity-bearing; see the field on `Algorithm::PGAS`.
    pub ancestor_sampling: bool,
    /// The binomial sampler this method's draws use. Hashed into the
    /// method identity by being a `Algorithm::PGAS` field.
    pub binomial: sim::rng::BinomialAlgorithm,
}

/// The kernel behind PGAS's θ-move acceptance rates: NUTS where the sampler
/// runs it (`nuts_active`, the predicate the sampler itself uses), random-walk
/// Metropolis-within-Gibbs otherwise. One function for the band the run
/// publishes when it begins and the band its findings apply when it ends.
pub(crate) fn theta_move_kernel(
    use_nuts: bool,
    compiled: &sim::CompiledModel,
) -> sim::inference::diagnostic::AcceptanceKernel {
    use sim::inference::diagnostic::AcceptanceKernel;
    if sim::inference::pgas::nuts_active(use_nuts, compiled) {
        AcceptanceKernel::Nuts
    } else {
        AcceptanceKernel::RandomWalk
    }
}

pub(crate) const DEFAULT_BURN_IN: usize = 2000;
const DEFAULT_THIN: usize = 5;

impl PgasMethodOpts {
    /// Build from an `Algorithm::PGAS { ... }` variant. Errors if
    /// `algorithm` is not the PGAS variant — caller's responsibility to
    /// dispatch.
    pub fn from_algorithm(algorithm: &super::config_v2::Algorithm) -> Result<Self, String> {
        match algorithm {
            super::config_v2::Algorithm::PGAS {
                chains, particles, sweeps, burn_in, thin,
                max_tree_depth, trajectory_warmup,
                csmc_sweeps_per_nuts, n_trajectories,
                dense_mass, use_nuts, ancestor_sampling, binomial,
                ..
            } => {
                Ok(PgasMethodOpts {
                    n_chains: *chains,
                    n_particles: *particles,
                    n_sweeps: *sweeps,
                    burn_in: burn_in.unwrap_or(DEFAULT_BURN_IN),
                    thin: thin.unwrap_or(DEFAULT_THIN),
                    max_tree_depth: *max_tree_depth,
                    trajectory_warmup: *trajectory_warmup,
                    csmc_sweeps_per_nuts: *csmc_sweeps_per_nuts,
                    n_trajectories: *n_trajectories,
                    dense_mass: *dense_mass,
                    use_nuts: *use_nuts,
                    ancestor_sampling: *ancestor_sampling,
                    binomial: *binomial,
                })
            }
            other => Err(format!(
                "PgasMethodOpts::from_algorithm: expected Algorithm::PGAS, got {}",
                other.method_name())),
        }
    }
}

// Per-method entry point for PGAS — wide because every flag is
// independent at the dispatch site (the run's files, opts struct, RNG seed,
// --resume, the resolved starts). Same pattern as
// `main::build_simulate_cas_sink` and `main::run_simulate`, both of which
// also carry this allow.
#[allow(clippy::too_many_arguments)]
#[expect(clippy::disallowed_methods, reason = "reads back from the running run's folder each chain's `resume_state.bin`, which `fit run` carried in from the base run through the run's `resumed_from` dependency, and the trajectories a resumed chain extends")]
pub fn run_method(
    fit: &super::config_v2::Problem,
    method: &super::config_v2::Method,
    files: &dyn super::output::RunWriter,
    pgas_opts: PgasMethodOpts,
    seed: u64,
    force: bool,
    // The leaf `--resume` continues, whose chain files the dispatcher has
    // carried into `files`; `None` for a fresh run.
    resume_base: Option<&Path>,
    // The leaf's resume-compatibility key (`cas::resume_guard`): recorded in
    // each chain's `resume_state.bin`, and checked against the base's under
    // `--resume`.
    resume_guard: &str,
    starts: &super::chain_starts::ResolvedStarts,
    // The method's liveness/progress heartbeat, owned by the runner so that
    // every method has one and every exit leaves a terminal record.
    heartbeat: &io::HeartbeatGuard,
    // The command's output handle: the checks the run shows are recorded on
    // it, and its findings go to the collector it holds.
    out: &mut crate::out::Out,
) -> Result<(Vec<usize>, Vec<sim::inference::reparam::MapValidationStats>), String> {
    let method_name = method.algorithm.method_name();
    let resume = resume_base.is_some();
    let estimate = &fit.estimate;
    let n_chains = pgas_opts.n_chains;
    let n_sweeps = pgas_opts.n_sweeps;
    let n_particles = pgas_opts.n_particles;
    let burn_in = pgas_opts.burn_in;
    let thin = pgas_opts.thin;
    let n_trajectories = pgas_opts.n_trajectories;
    let use_nuts = pgas_opts.use_nuts;
    let dense_mass = pgas_opts.dense_mass;

    if !force && !resume && files.opened(super::state::FIT_STATE_FILE) {
        out.say(format_args!("{}", crate::out::paint::stderr().paint(&format!(
            "pgas results already exist in {}. Use --force to re-run or --resume to continue.",
            files.folder().display()), Style::Warn)));
        return Ok((Vec::new(), Vec::new()));
    }

    let collector = out.collector();

    // Build FitRunConfig (reuse existing builder). cooling_target_iters
    // is IF2-specific and never read by PGAS — pass 1 as a harmless value.
    // PGAS refuses boxed targets and (when NUTS is active) requires second
    // derivatives of every selected reparameterization's `to_model`.
    let pgas_caps = if use_nuts {
        sim::inference::parameter_plan::PlanCapabilities::GRADIENT_SAMPLER
    } else {
        sim::inference::parameter_plan::PlanCapabilities::PGAS_MH
    };
    let mut config = FitRunConfig::build_with_reparams(
        fit,
        Some(&method.algorithm),
        &super::steps::ResolvedSteps::None,
        &method.reparameterizations,
        pgas_caps,
        n_chains,
        n_particles,
        1,
        1.0,
        1,
        seed,
    )?;
    config.starts_seed = method.starts_seed.unwrap_or(seed);
    if !method.reparameterizations.is_empty() {
        out.say(format_args!(
            "  reparameterizations: [{}] (active: [{}])",
            method.reparameterizations.join(", "),
            config.parameter_plan.active_names().join(", ")
        ));
    }

    let dt = config.if2_config.dt;

    // Unsupported rate/observation/σ² gradients are refused inside `run_pgas`
    // (the preflight scans the emitted `DerivEntry` maps for `Unsupported`). The
    // case the preflight cannot see is a parameter reaching a forcing/table
    // coefficient only through an initial condition: camdl emits no gradient
    // for IC expressions, so NUTS would sample against a flat surface. This
    // source-level scan is the only place that classifies it — refuse it here.
    if use_nuts {
        let estimated: std::collections::HashSet<String> =
            config.layout.estimated().iter().map(|s| s.name.clone()).collect();
        let offenders = super::coeff_guard::ic_coefficient_only_estimated(&config.model, &estimated);
        if !offenders.is_empty() {
            return Err(super::coeff_guard::nuts_guard_error(&offenders));
        }
    }

    // PGAS produces Bayesian posteriors. A credible interval reported as
    // "Bayesian" under a silently improper-uniform prior (Prior::Flat) is a
    // rescaled likelihood profile, and a reader acting on it would take it
    // for a posterior. Resolve priors with their source labels so the run can
    // refuse when any estimated parameter has no prior.
    let resolved: Vec<(Prior, &'static str)> = config.layout.estimated().iter()
        .map(|spec| super::runner::resolve_prior(&spec.name, estimate, &config.model))
        .collect();
    let missing_priors: Vec<&str> = config.layout.estimated().iter()
        .zip(&resolved)
        .filter(|(_, (_, src))| *src == "flat (default)")
        .map(|(spec, _)| spec.name.as_str())
        .collect();
    if !missing_priors.is_empty() {
        return Err(format!(
            "pgas refuses to run with implicit improper-uniform priors. \
             The following estimated parameters have no prior: {}. \
             Add a `[estimate.<name>.prior]` block in fit.toml or a `~` \
             prior in the model. To opt into uniform priors explicitly, \
             use `prior = {{ uniform = {{ lower = ..., upper = ... }} }}`.",
            missing_priors.join(", ")
        ));
    }
    let priors: Vec<Prior> = resolved.into_iter().map(|(p, _)| p).collect();

    // Active interventions + events — makes the scenario/enable default
    // visible before sampling, so a forgotten `scenario = "..."` doesn't
    // hide as "0 of N firing" behind a 6-hour chain.
    crate::util::print_scheduled_actions_summary(out, &config.model_declared, &config.model);
    crate::util::print_observations_summary(out, &config.model);
    for c in super::report::obs_stream_checks(&config.model) {
        out.check(c);
    }

    // Report priors
    let any_non_flat = priors.iter().any(|p| !matches!(p, Prior::Fixed(Density::Flat)));
    if any_non_flat {
        out.say("  priors:");
        for (spec, prior) in config.layout.estimated().iter().zip(&priors) {
            match prior {
                Prior::Fixed(Density::Flat) => {},
                Prior::Fixed(Density::Uniform { lower, upper }) => {
                    out.say(format_args!("    {:12} Uniform({:.4}, {:.4})", spec.name, lower, upper));
                }
                Prior::Fixed(Density::Normal { mean, sd }) => {
                    out.say(format_args!("    {:12} Normal({:.4}, {:.4})", spec.name, mean, sd));
                }
                Prior::Fixed(Density::TransformedNormal { mean, sd }) => {
                    out.say(format_args!("    {:12} LogNormal(mu={:.4}, sigma={:.4}) → median={:.1}",
                        spec.name, mean, sd, mean.exp()));
                }
                Prior::Fixed(Density::HalfNormal { sigma }) => {
                    out.say(format_args!("    {:12} HalfNormal(sigma={:.4})", spec.name, sigma));
                }
                Prior::Fixed(Density::Beta { alpha, beta }) => {
                    let mode = if *alpha > 1.0 && *beta > 1.0 {
                        (alpha - 1.0) / (alpha + beta - 2.0)
                    } else { 0.5 };
                    out.say(format_args!("    {:12} Beta({:.2}, {:.2}) → mode={:.3}",
                        spec.name, alpha, beta, mode));
                }
                Prior::Fixed(Density::Gamma { shape, rate }) => {
                    out.say(format_args!("    {:12} Gamma(shape={:.4}, rate={:.4})",
                        spec.name, shape, rate));
                }
                Prior::Fixed(Density::Exponential { rate }) => {
                    out.say(format_args!("    {:12} Exponential(rate={:.4})", spec.name, rate));
                }
                Prior::Fixed(Density::LogUniform { lower, upper }) => {
                    out.say(format_args!("    {:12} LogUniform({:.4e}, {:.4e})", spec.name, lower, upper));
                }
                Prior::Fixed(Density::TruncatedNormal { mean, sd, lower, upper }) => {
                    out.say(format_args!("    {:12} TruncatedNormal(mean={:.4}, sd={:.4}) on [{:.4}, {:.4}]",
                        spec.name, mean, sd, lower, upper));
                }
                Prior::Hierarchical(d) => {
                    // The full hierarchical metadata (pool_over, named args) lives
                    // in the IR; the runtime Prior carries only the resolved
                    // density shape, so read the display detail from the model.
                    let ir_h = config.model.parameters.iter()
                        .find(|p| p.name == spec.name)
                        .and_then(|p| p.hierarchical());
                    match ir_h {
                        Some(h) => {
                            let parents: Vec<String> = h.args.values()
                                .filter_map(|e| if let ir::expr::Expr::Param(p) = e {
                                    Some(p.param.clone())
                                } else { None })
                                .collect();
                            out.say(format_args!("    {:12} Hierarchical {}(...) | pool_over={} | parents=[{}]",
                                spec.name, h.kind, h.pool_over, parents.join(", ")));
                        }
                        None => out.say(format_args!("    {:12} Hierarchical {}(...)", spec.name, d.kind_str())),
                    }
                }
            }
        }
    }

    // The resume key: this leaf's CAS identity less its extension dimension
    // (`cas::resume_guard`), so resume accepts a chain state exactly when
    // every input but the sweep count is the one the base ran under.
    let config_hash = resume_guard.to_string();

    // Load resume states if --resume
    let resume_states: Vec<Option<ChainResumeState>> = if resume {
        let mut states = Vec::with_capacity(n_chains);
        let mut any_failed = false;
        for chain in ChainIndex::all(n_chains) {
            let path: PathBuf = chain.dir_in(files.folder()).join("resume_state.bin");
            match std::fs::read(&path) {
                Ok(data) => match bincode::deserialize::<ChainResumeState>(&data) {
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
                        out.say(format_args!("  chain {}: resuming from sweep {}", chain, state.completed_sweeps));
                        if !config.parameter_plan.has_joint_blocks() {
                            let structural = config.layout.structural_estimated_params();
                            if let Some(gap) = sim::inference::types::z_restore_gaps(
                                &state.param_names, &state.transformed, &structural)
                            {
                                out.say(format_args!("{gap}"));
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
                 These are written automatically at the end of every PGAS run.\n  \
                 If the original run was interrupted before saving, use --force to \
                 start fresh.".to_string());
        }
        states
    } else {
        vec![None; n_chains]
    };
    // The sweep each resumed chain begins this call at: its base's completed
    // sweeps. The rows below it in the chain's files are the base's.
    let boundary: Vec<usize> = resume_states.iter()
        .map(|s| s.as_ref().map_or(0, |s| s.completed_sweeps))
        .collect();

    // Per-chain starting parameters under the resolved `starts` rule
    // (`chain_starts::draw_chain_starts`).
    let drawn = super::runner::draw_chain_starts_for(&config, estimate, starts, n_chains, config.starts_seed)
        .map_err(|e| format!("pgas: {e}"))?;
    for note in super::chain_starts::from_fit_selection_notes(&drawn) {
        out.say(format_args!("  {} {}", crate::out::paint::note_tag(), note));
    }
    for note in super::chain_starts::check_params_redraw_notes(&drawn, "chain") {
        out.say(format_args!("  {} {}", crate::out::paint::note_tag(), note));
    }
    super::runner::refuse_starts_on_an_end(&config, &drawn).map_err(|e| format!("pgas: {e}"))?;
    let chain_vecs = drawn
        .instantiate_all(&config.layout, &super::layout::GridPoint::empty())
        .map_err(|e| format!("pgas: {e}"))?;
    let chain_slices: Vec<&[f64]> = chain_vecs.iter().map(|v| v.as_slice()).collect();
    let reparam_validation = config.parameter_plan
        .validate_starts(&chain_slices)
        .map_err(|e| format!("pgas: {e}"))?;
    let structural_est = config.layout.structural_estimated_params();

    out.say(format_args!("\npgas: {} chains × {} sweeps × {} particles, burn_in={}, thin={}",
        n_chains, n_sweeps, n_particles, burn_in, thin));
    out.say(format_args!("  chain starts: starts = {} (per-parameter ranges below)",
        starts.rule.spelled()));
    for spec in config.layout.estimated() {
        let vals: Vec<f64> = chain_vecs.iter().map(|p| p.as_slice()[spec.index]).collect();
        out.say(format_args!("    {:12} [{:.4} .. {:.4}]", spec.name,
            vals.iter().cloned().fold(f64::INFINITY, f64::min),
            vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max)));
    }
    out.say(format_args!("  estimated output: {} posterior samples per chain",
        (n_sweeps.saturating_sub(burn_in)) / thin));

    // Latent paths are spaced over the retained draws, not over the sweeps,
    // so every written path lands on a draw a consumer can join it to.
    // Resolved here — before a single sweep runs — so the counts reported at
    // configuration time and the sweeps actually written come from one place.
    let traj_plan = TrajectoryStridePlan::resolve(n_sweeps, burn_in, n_trajectories, thin);
    out.say(format_args!("  saved latent paths: {} per chain, {} of them forkable \
        (one every {} of {} retained draws, thin {})",
        traj_plan.n_saved, traj_plan.n_forkable,
        traj_plan.draw_stride.map_or("—".to_string(), |s| s.to_string()),
        traj_plan.n_draws, thin));

    // The audit sidecar, captured before any sweep runs so a watcher can read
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
    let can_redraw = super::chain_starts::can_redraw(&starts.rule);

    let t0 = std::time::Instant::now();

    // Per-chain NUTS diagnostics surfaced from PGASResult.
    // Indexed by chain_id, populated inside the parallel closure via Mutex
    // (only written once per chain). Consumed after the loop to wire
    // DiagnosticKind::DivergentTransitions / MaxTreeDepthHits.
    #[derive(Clone, Default)]
    struct ChainNutsDiag {
        n_divergent_post_burn:    usize,
        n_max_treedepth_post_burn: usize,
    }
    let chain_nuts: std::sync::Mutex<Vec<ChainNutsDiag>> =
        std::sync::Mutex::new(vec![ChainNutsDiag::default(); n_chains]);

    // The sweep index of every latent path each chain actually wrote,
    // indexed by chain_id and filled inside the parallel closure (the pattern
    // `chain_nuts` uses). Intersected with each chain's retained draws after
    // the loop to get the measured saved-vs-forkable counts for the summary —
    // a resumed chain, or one whose substep record was incoherent on some
    // sweep, writes fewer than `traj_plan` projects.
    let chain_saved_sweeps: std::sync::Mutex<Vec<Vec<usize>>> =
        std::sync::Mutex::new(vec![Vec::new(); n_chains]);

    // Each chain's saved posterior paths, flattened, retained past the chain's
    // own `trajectories.tsv` write so the method can reduce them across chains
    // (`latent_convergence`). Indexed by chain_id, filled inside the parallel
    // closure (the pattern `chain_nuts` uses); `None` for a chain that saved
    // no path. Chains run in parallel, so holding every chain's block at once
    // does not raise the peak beyond what the writers already held.
    let chain_paths: std::sync::Mutex<Vec<Option<super::latent_convergence::ChainPaths>>> =
        std::sync::Mutex::new((0..n_chains).map(|_| None).collect());

    // Each chain's representative `(θ, x)` draw for the cross-chain
    // path/parameter compatibility matrix, indexed by chain_id and filled
    // inside the parallel closure (the pattern `chain_nuts` uses). `None` for a
    // chain that never sampled — a start refused as `BadInit` has no path, so
    // it is omitted from the matrix rather than given a null row.
    //
    // Both halves come from `PGASResult`'s end-of-run chain state, which is
    // one instant: `final_trajectory` and `resume_state.params` are both
    // `chain.*` cloned adjacently at the end of the final sweep
    // (`sim/inference/pgas.rs`). Taking θ from `sweeps.last()` instead would
    // pair the last retained sweep's parameters with the final sweep's path —
    // the same sweep only when `thin` divides the post-burn-in count, and a
    // silent cross term otherwise, which is exactly the entry the diagonal must
    // not be.
    // Each chain's count of retained draws given a restart state and of those
    // whose path was incoherent and got none, indexed by chain_id and filled
    // inside the parallel closure (the pattern `chain_nuts` uses).
    let chain_restarts: std::sync::Mutex<Vec<(usize, usize)>> =
        std::sync::Mutex::new(vec![(0, 0); n_chains]);
    // The columns of every chain's `restart_states.tsv`, chain-invariant.
    let restart_layout = super::restart_states::RestartLayout {
        params: config.layout.estimated().iter().map(|s| s.name.clone()).collect(),
        compartments: config.compiled.int_local_to_global.iter()
            .map(|&g| config.compiled.model.compartments[g].name.clone())
            .collect(),
        slots: config.build_obs_model().incidence_streams().into_iter().map(|(n, _)| n).collect(),
    };

    let chain_final_draw: std::sync::Mutex<Vec<ChainFinalDraw>> =
        std::sync::Mutex::new((0..n_chains).map(|_| None).collect());

    // Per-chain progress bars (mirrors IF2 / PMMH). One `Reporter` hands out a
    // `Task` per chain, rendered as a coordinated stack; the Reporter honors
    // --progress (Pretty=bars, Plain=throttled `chain N pos/len ll=…` log
    // lines, None=silent). The metric is the cold-chain complete-data
    // log-likelihood the sampler already reports each sweep — no new compute.
    let reporter = crate::out::progress::Reporter::new();
    let bars: Vec<crate::out::progress::Task> = (0..n_chains)
        .map(|chain_id| reporter.task(n_sweeps as u64, format!("chain {}", ChainIndex(chain_id)), "sweeps")
            .starting_at(resume_states[chain_id].as_ref().map_or(0, |s| s.completed_sweeps as u64))
            .recording(out.events(), chain_id))
        .collect();

    // The run's liveness/progress heartbeat, built by the runner
    // (`fit::method_heartbeat`) and passed in. A background thread writes
    // `progress.json` into the method dir on a fixed wall-clock timer —
    // independent of sweep cadence, because one spatial PGAS sweep can take
    // minutes and a sweep-boundary heartbeat would be as stale as the trace.
    // Each chain only `bump`s a shared atomic (no I/O), so this cannot affect
    // any fit number.
    // The roster went in with it, so the artifact can say "1 of 24 sampling"
    // from the first write. A chain is refused at its start, so how
    // many of the chains paid for are running is knowable in the first minutes;
    // `fit_state.toml` and `diagnostics.json` report the same thing only after
    // the method finishes, which on a multi-hour fit is hours too late to act
    // on. Each chain reports below when a worker picks it up, when it is
    // refused, and when it finishes.

    // Posterior-trajectory output metadata, computed once and shared across the
    // per-chain writers (the model is shared, so these are chain-invariant).
    // `model_hash` is the structural model identity (the `# camdl-trajectories`
    // header + manifest `model_hash`); `date_origin` reuses `simulate`'s
    // calendar formatting when the model declares an `origin`.
    let traj_model_hash = crate::resolve::model_identity_from_ir(&config.model_ir_json);
    let traj_date_origin: Option<(String, String)> = config.model.origin.as_ref()
        .map(|o| (o.clone(), config.model.time_unit.clone()));
    let traj_calendar = ir::caltime::CalendarAxis::from_model(&config.model)
        .unwrap_or_else(|e| super::abandon_method(out, format!("error: {e}")));
    // The column layout of every chain's `trajectories.tsv` and of the dense
    // block `latent_convergence` reduces across chains — chain-invariant, so
    // built once and named once.
    let traj_columns = {
        let incidence_stream_names: Vec<String> = config.build_obs_model()
            .incidence_streams().iter().map(|(n, _)| n.clone()).collect();
        TrajColumnSpec::from_model(&config.compiled.model, &incidence_stream_names)
    };

    // Run chains in parallel (each chain is independent: own seed, own
    // trajectory, own RNG), at most one per worker so a started chain is never
    // displaced by another (`chain_fanout`). Same pattern as PMMH.
    //
    // Each chain yields `Ok(Some(result))`, or `Ok(None)` when `run_pgas`
    // refuses its start with `NonFiniteChainStart` — skipped with a
    // `BadInit` diagnostic and omitted from every downstream number
    // (draws.tsv, R̂/ESS, the MAP `fit_state`), surviving chains continue. An
    // `Err` is a structural failure: the model/config cannot run, so the whole
    // fit aborts rather than reporting a partial posterior — the first such
    // error in chain order is propagated once every chain has returned.
    // Mirrors PMMH (`pmmh.rs`) and IF2 (`runner.rs`), which do the same for
    // `PFDegenerate`.
    let all_results: Vec<Result<Option<(usize, Vec<PGASSweep>, Vec<f64>)>, String>> =
        super::chain_fanout::run_chains(n_chains, |chain_id| {
            let chain = ChainIndex(chain_id);
            let chain_seed = crate::util::derive_chain_seed(seed, chain_id);
            let chain_dir = chain.dir_in(files.folder());
            let task = &bars[chain_id];
            // Here, at the top of the closure, is the moment a worker
            // picked this chain up — a chain still queued behind the pool has
            // not run this line and so has no row, which is what separates
            // "queued" from "refused" in the artifact.
            heartbeat.chain(chain_id, io::progress::ChainState::Running);

            let pgas_config = PGASConfig {
                // From the method field, so the sampler that runs is the
                // one the method's address names.
                binomial: pgas_opts.binomial,
                n_particles,
                n_sweeps,
                burn_in,
                thin,
                dt,
                use_nuts,
                dense_mass,
                max_tree_depth: pgas_opts.max_tree_depth,
                trajectory_warmup: pgas_opts.trajectory_warmup,
                csmc_sweeps_per_nuts: pgas_opts.csmc_sweeps_per_nuts,
                // PGAS steps on its grid. `FitRunConfig::build` has refused any
                // period boundary off it (`refuse_periods_off_the_grid`),
                // so the snap grid scores every row on its own period.
                step_policy: sim::schedule::StepPolicy::Snap,
                ancestor_sampling: pgas_opts.ancestor_sampling,
            };

            // Build multi-stream observation model (evaluates with params at call time)
            let compiled = &*config.compiled;
            let obs_model = config.build_obs_model();

            let observations: Vec<sim::inference::particle_filter::Observation> =
                config.observations.iter()
                    .map(|o| sim::inference::particle_filter::Observation {
                        time: o.time, value: o.value,
                    })
                    .collect();

            // Streaming trace file — append when resuming, create when fresh
            let trace_name = format!("{}/trace.tsv", chain.dir_name());
            let is_resuming = resume_states[chain_id].is_some();
            let param_names: Vec<String> = config.layout.estimated().iter()
                .map(|s| s.name.clone()).collect();
            // `renewal_b0 … renewal_b9` carry `trajectory_renewal`
            // resolved in time — bin `b` is renewal over the `b`-th tenth of
            // the substeps. Averaged down the column over post-burn-in sweeps
            // they are the update-rate-against-t plot that Lindsten, Jordan &
            // Schön (2014, JMLR 15:2145-2184, Fig. 1) and Chopin & Singh (2015,
            // Bernoulli 21:1855-1883) both recommend in place of a rule for
            // choosing the particle count. They sit between the aggregate and
            // the ancestor-sampling counters because the three are read
            // together: the profile says where the path is stuck, `as_accept`
            // and `as_proposed` say why.
            // `obs_ll` resolved by declared stream. Names come from the
            // obs model itself, in the same order as `PGASSweep::obs_ll_per_stream`,
            // so a label and the value beneath it cannot come from two orderings.
            let obs_ll_stream_columns: Vec<String> = obs_model.stream_names().iter()
                .map(|n| super::loglik::trace_col_obs_ll_stream(n))
                .collect();
            let mut trace_columns: Vec<&str> =
                Vec::with_capacity(2 * RENEWAL_BINS + 25 + obs_ll_stream_columns.len());
            trace_columns.push("trajectory_renewal");
            trace_columns.extend(RENEWAL_BIN_COLUMNS);
            // `collapsed_windows` is how many of the sweep's
            // observation windows left every particle at zero density, and
            // `min_alive` is the fewest particles any of those windows left
            // able to be drawn. A non-zero `collapsed_windows` is a sweep whose
            // filter found no trajectory explaining the data; `min_alive` is
            // the near miss the count alone cannot show — 1 and `n_particles`
            // are the same row on every other column. They sit beside
            // `trajectory_renewal` because the two are read together: renewal
            // says whether the path moved, these say whether the selection had
            // anything to choose from.
            trace_columns.extend(["collapsed_windows", "min_alive"]);
            // `min_ess` is the smallest effective sample size the
            // filter's weights had at any observation of the sweep, and
            // `min_ess_t` the observation time it happened at. `min_alive`
            // counts finite weights and a finite weight can be negligible;
            // this is the number the resample after that observation actually
            // drew from. `NA` when the sweep scored no observation.
            trace_columns.extend(["min_ess", "min_ess_t"]);
            // `as_opportunity` is how many substeps in the sweep drew
            // an ancestry, which is the only place an ancestor move is legal.
            // It is not the observation count: the weights an observation
            // produces are consumed by the following substep, so a terminal
            // observation contributes none. Read it as the denominator behind
            // `as_proposed` — a low renewal with `as_opportunity` near zero is
            // a schedule with nowhere to renew, not a sampler that will not.
            // The three complete-data components are named by the shared
            // constants, so the writer here and the readers in
            // `chain_diagnostics` cannot drift on a column name.
            // `as_finite_frac` / `as_admissible_frac` / `as_starved`: the
            // ancestor-move starvation instrument — mean fraction of the
            // ensemble with a finite Eq.-(17) weight before / after the
            // SpliceGuard mask, and the count of AS steps left with no
            // alternative ancestor at all. Read them with `as_accept`: a low
            // acceptance at near-zero admissible fraction is the density's
            // support starving the move (no proposal can fix the ratio's
            // denominator), while a low acceptance at a healthy admissible
            // fraction blames the proposal/suffix ratio instead. Field docs on
            // `CSMCDiagnostics` carry the full reading.
            // `as_ess_pre` / `as_ess_post`: the effective sample size
            // `(Σw)²/Σw²` of those same two weight vectors. These are particle
            // counts, not fractions like the two columns before them — read
            // `as_ess_post` against `as_admissible_frac × particles`, the
            // candidates it is an effective count of. A count of candidates is
            // not a count of choices: a quarter of several thousand particles
            // may carry a finite weight, and if one of them holds most of the
            // mass the categorical has one real choice. Both sides are kept because the guard can lower the count
            // and raise the ESS by removing a dominant infeasible candidate —
            // "the density concentrates the draw" and "the guard concentrates
            // it" have different remedies, and the post-mask number alone
            // cannot tell them apart.
            // `as_accept_b0 … as_accept_b9`: the acceptance rate
            // resolved by position in the trajectory, over the same tenths as
            // `renewal_b0 … renewal_b9`. The sweep-level `as_accept` averages
            // over exactly the gradient worth measuring — the claim under test
            // is that a splice gets harder the further back it happens, because
            // more subsequent recorded history has to stay plausible under the
            // new ancestor — so a profile falling toward `b0` supports that
            // claim and a flat profile refutes it. `NA` for a bin where the
            // Metropolis step never ran: no proposal is no data, not an
            // acceptance rate of zero.
            trace_columns.extend(["as_opportunity", "as_accept", "as_proposed"]);
            trace_columns.extend(AS_ACCEPT_BIN_COLUMNS);
            // `as_logalpha_median` / `as_logalpha_near` / `as_logalpha_n`:
            // the Eq.-(21) acceptance *ratio* behind those decisions,
            // which the accept test computes and discards. The ESS columns
            // below say how the proposal chooses; these say why the accept test
            // rejects. A median near −20 is a remaining history that is
            // hopeless under any other ancestor, and no proposal helps; a
            // median far down with `as_logalpha_near` well above zero is a
            // distribution with real mass at parity, and a proposal that
            // preferred those candidates would land the move. The median and
            // never the mean: a log ratio's mean is dominated by its left tail
            // and would report "hopeless" of the second case. `as_logalpha_n`
            // is the sample size — the proposals whose ratio was finite, the
            // rest having been refused as zero-density.
            trace_columns.extend([
                  "as_logalpha_median", "as_logalpha_near", "as_logalpha_n",
                  "as_finite_frac", "as_admissible_frac",
                  "as_ess_pre", "as_ess_post", "as_starved",
                  super::loglik::TRACE_COL_TRANSITION_LL,
                  super::loglik::TRACE_COL_OBS_LL,
                  super::loglik::TRACE_COL_INITIAL_STATE_LL]);
            // The per-stream decomposition of `obs_ll` sits directly after the
            // three components it refines, so the block reads as
            // `obs_ll = Σ obs_ll_<stream>` left to right.
            trace_columns.extend(obs_ll_stream_columns.iter().map(String::as_str));
            trace_columns.extend(["tree_depth", "n_leapfrog", "step_size", "accept_stat",
                  "n_divergent", "energy"]);
            let trace_writer = super::trace_writer::TraceWriter::new(
                files, &trace_name, "sweep", "log_complete_data_ll",
                &trace_columns,
                &param_names, is_resuming,
            );

            let chain_start = std::time::Instant::now();

            // Trajectory save stride: evenly space n_trajectories across the
            // retained draws. Resolved once above so the count
            // reported at configuration time and the sweeps actually written
            // cannot disagree; `None` means no path is saved at all.
            let draw_stride = traj_plan.draw_stride;

            // Shared posterior-trajectory output. The per-substep reference
            // path of each saved sweep projects into the `simulate`
            // `Trajectory` type via the `SubstepRecord → Snapshot` adapter;
            // one tidy/long `trajectories.tsv` (all draws stacked, leading
            // `chain draw time` id columns) plus a `trajectories.json`
            // manifest.
            //
            // `inc_<stream>` columns come from the observation model's `FlowSum`
            // projection applied to the substep flows — never a
            // finite-difference of compartment counts, which events and
            // `balance` also change.
            let incidence_streams = obs_model.incidence_streams();
            let traj_columns = &traj_columns;
            // Accumulate saved draws; the callback runs once per sweep, in order,
            // within this chain (rayon parallelism is across chains), so a
            // single-threaded RefCell accumulator is sound.
            let saved_draws: RefCell<Vec<PosteriorDraw>> = RefCell::new(Vec::new());
            // Every retained draw's restart state, as rows of this chain's
            // `restart_states.tsv`, and the retained draws whose path was
            // incoherent and has none. The callback replays the observation
            // model's bins over the path on the substep grid the sampler
            // scores (`StepPolicy::Snap`, above).
            let t_start = compiled.model.simulation.t_start;
            let obs_at_substep = sim::inference::pgas::build_obs_at_substep(&observations, t_start, dt)
                .map_err(|e| format!("pgas chain {}: {e}", chain))?;
            let restart_rows: RefCell<String> = RefCell::new(String::new());
            let restart_counts: std::cell::Cell<(usize, usize)> = std::cell::Cell::new((0, 0));

            let progress_cb = |sweep: usize, result: &PGASSweep, traj: &PGASTrajectory| {
                // Stream trace row via shared TraceWriter
                let log_prior: f64 = config.layout.estimated().iter().zip(priors.iter())
                    .map(|(spec, prior)| {
                        let z = spec.to_transformed(result.params[spec.index]);
                        prior.log_density(&spec.prior_point(z))
                    })
                    .sum();
                let log_posterior = result.log_complete_data_ll + log_prior;
                let param_vals: Vec<f64> = config.layout.estimated().iter()
                    .map(|s| result.params[s.index]).collect();
                let renewal = format!("{:.4}", result.csmc_diag.trajectory_renewal);
                // Renewal per time bin. `NA` for a bin holding no
                // substep — the same convention as `as_accept` below, and for
                // the same reason: no data is not a renewal of zero.
                let renewal_bins: Vec<String> = result.csmc_diag.renewal_by_bin.iter()
                    .map(|&r| if r.is_finite() { format!("{r:.4}") } else { "NA".to_string() })
                    .collect();
                // Whether this sweep's filter weights ever left nothing
                // to draw from, and how close they came.
                let collapsed_windows_str =
                    result.csmc_diag.weight_collapse.n_windows.to_string();
                let min_alive_str = result.csmc_diag.weight_collapse.min_alive.to_string();
                // The worst filter ESS of the sweep and the observation
                // it happened at, keyed back to a time through the same slice
                // the sweep scored.
                let (min_ess_str, min_ess_t_str) =
                    match result.csmc_diag.weight_collapse.min_ess() {
                        Some((obs_idx, ess)) => (
                            format!("{ess:.2}"),
                            crate::quantile::fmt_time(observations[obs_idx].time),
                        ),
                        None => ("NA".to_string(), "NA".to_string()),
                    };
                // The ancestor-sampling Metropolis acceptance
                // rate, with its denominator alongside. `NA` means the step
                // never ran (no alternative ancestor was admissible), which is
                // a different diagnosis from an acceptance rate of 0.
                let as_rate = result.csmc_diag.as_accept_rate();
                let as_accept_str = if as_rate.is_finite() {
                    format!("{:.4}", as_rate)
                } else {
                    "NA".to_string()
                };
                let as_proposed_str = result.csmc_diag.n_as_proposed.to_string();
                let as_opportunity_str = result.csmc_diag.n_resampled.to_string();
                // The same acceptance resolved by position in the
                // series. `NA` for a bin where the Metropolis step never ran —
                // the `renewal_b<n>` convention, and for the same reason.
                let as_accept_bins: Vec<String> = result.csmc_diag.as_accept_by_bin.iter()
                    .map(|&r| if r.is_finite() { format!("{r:.4}") } else { "NA".to_string() })
                    .collect();
                // The acceptance ratio's own distribution. `NA` when
                // the sweep made no proposal with a finite ratio — which
                // includes a sweep that proposed and had every proposal refused
                // as zero-density, so `as_logalpha_n` travels beside them.
                // Four decimals: the median is a log ratio in nats, which runs
                // to the hundreds, and the fraction is in [0,1].
                let fmt_logalpha = |v: f64| if v.is_finite() {
                    format!("{v:.4}")
                } else {
                    "NA".to_string()
                };
                let as_logalpha_median_str =
                    fmt_logalpha(result.csmc_diag.as_logalpha_median);
                let as_logalpha_near_str =
                    fmt_logalpha(result.csmc_diag.as_logalpha_near);
                let as_logalpha_n_str = result.csmc_diag.n_as_logalpha.to_string();
                // Starvation instrument: `NA` when no AS step ran this sweep,
                // same convention as `as_accept`.
                let fmt_frac = |v: f64| if v.is_finite() {
                    format!("{v:.6}")
                } else {
                    "NA".to_string()
                };
                let as_finite_frac_str = fmt_frac(result.csmc_diag.as_finite_frac);
                let as_admissible_frac_str = fmt_frac(result.csmc_diag.as_admissible_frac);
                // Effective particle counts, so two decimals rather
                // than the fractions' six. `NA` when no AS step this sweep had
                // a selectable weight to measure — not 0, which would read as a
                // measured collapse.
                let fmt_ess = |v: f64| if v.is_finite() {
                    format!("{v:.2}")
                } else {
                    "NA".to_string()
                };
                let as_ess_pre_str = fmt_ess(result.csmc_diag.as_ess_pre);
                let as_ess_post_str = fmt_ess(result.csmc_diag.as_ess_post);
                let as_starved_str = result.csmc_diag.n_as_starved.to_string();
                let transition_ll_str = format!("{:.4}", result.transition_ll);
                let obs_ll_str = format!("{:.4}", result.obs_ll);
                let initial_state_ll_str = format!("{:.4}", result.initial_state_ll);
                // One value per declared stream, same order as the
                // header block built from `obs_model.stream_names()`.
                let obs_ll_stream_strs: Vec<String> = result.obs_ll_per_stream.iter()
                    .map(|v| format!("{v:.4}"))
                    .collect();
                // Per-sweep cold-chain NUTS diagnostics.
                let nd = &result.nuts;
                let tree_depth_str = nd.tree_depth.to_string();
                let n_leapfrog_str = nd.n_leapfrog.to_string();
                let step_size_str = format!("{:.6}", nd.step_size);
                let accept_stat_str = format!("{:.4}", nd.accept_stat);
                let n_divergent_str = nd.n_divergent.to_string();
                let energy_str = format!("{:.4}", nd.energy);
                let mut extra: Vec<&str> =
                    Vec::with_capacity(2 * RENEWAL_BINS + 25 + obs_ll_stream_strs.len());
                extra.push(&renewal);
                extra.extend(renewal_bins.iter().map(String::as_str));
                extra.extend([collapsed_windows_str.as_str(), min_alive_str.as_str()]);
                extra.extend([min_ess_str.as_str(), min_ess_t_str.as_str()]);
                extra.extend([
                    as_opportunity_str.as_str(),
                    as_accept_str.as_str(), as_proposed_str.as_str(),
                ]);
                extra.extend(as_accept_bins.iter().map(String::as_str));
                extra.extend([
                    as_logalpha_median_str.as_str(), as_logalpha_near_str.as_str(),
                    as_logalpha_n_str.as_str(),
                    as_finite_frac_str.as_str(), as_admissible_frac_str.as_str(),
                    as_ess_pre_str.as_str(), as_ess_post_str.as_str(),
                    as_starved_str.as_str(),
                    transition_ll_str.as_str(), obs_ll_str.as_str(),
                    initial_state_ll_str.as_str(),
                ]);
                extra.extend(obs_ll_stream_strs.iter().map(String::as_str));
                extra.extend([
                    tree_depth_str.as_str(), n_leapfrog_str.as_str(), step_size_str.as_str(),
                    accept_stat_str.as_str(), n_divergent_str.as_str(), energy_str.as_str(),
                ]);
                trace_writer.write_row(
                    sweep, result.log_complete_data_ll, log_posterior,
                    &extra,
                    &param_vals,
                );

                // Save posterior trajectory sample. The adapter takes
                // `counts_after` (via `coherent_counts_after`) + the
                // per-substep flows, stamps each snapshot at `t0 + dt_substep`,
                // and projects `inc_<stream>` from the substep flows. Drops the
                // density internals (`counts_before`, `gammas`, `dt_substep` as a
                // field). On an incoherent record (an AS-join corruption the
                // adapter can't reconcile) the draw is skipped with a status line
                // rather than silently emitting a backflowing path.
                // Every retained draw gets a restart state; one whose path is
                // incoherent gets none and is counted, so a forecast from the
                // fit's states refuses the fit rather than run on the others.
                if sweep >= burn_in && (sweep - burn_in).is_multiple_of(thin) {
                    let (written, skipped) = restart_counts.get();
                    let row = sim::inference::restart::RestartState::at_end_of(traj, &obs_model, &obs_at_substep, t_start)
                        .and_then(|r| restart_layout.row(chain_id, sweep, &param_vals, &r));
                    match row {
                        Ok(row) => {
                            restart_rows.borrow_mut().push_str(&row);
                            restart_counts.set((written + 1, skipped));
                        }
                        Err(e) => {
                            out.milestone("pgas-restart", format!("no restart state for draw {sweep}: {e}"));
                            restart_counts.set((written, skipped + 1));
                        }
                    }
                }
                if sweep >= burn_in
                    && writes_path(sweep - burn_in, thin, draw_stride)
                {
                    match traj.to_trajectory(&incidence_streams) {
                        Err(e) => out.milestone("pgas-traj",
                            format!("skipping trajectory {sweep} (incoherent record): {e}")),
                        Ok((path_traj, incidence)) => {
                            saved_draws.borrow_mut().push(PosteriorDraw {
                                chain: chain_id,
                                draw: sweep,
                                path: path_traj,
                                incidence,
                            });
                        }
                    }
                }

                // Passive bar tick. The callback fires once per sweep in order,
                // so `inc(1)` tracks position = sweep+1 exactly. The metric is
                // the cold-chain complete-data loglik the sampler already
                // reports — fed as `CompleteData` so the live feed reads
                // `ll(complete)=…`, not the bare `ll=…` that means a marginal
                // for every other method. `Task` handles Pretty
                // (redraw) / Plain (`chain N pos/len ll(complete)=…`) / None.
                task.set(crate::out::progress::ll_kind(
                    result.log_complete_data_ll,
                    LoglikType::CompleteData,
                ));
                task.inc(1);

                // Report progress to the shared heartbeat (monotonic
                // fetch_max across the parallel chains; phase derived from
                // burn_in). Cheap atomic — no I/O on the sweep path.
                heartbeat.bump(sweep as u64);
                super::stop_if_refused(out);
            };

            // A spread start the sampler refuses at its first sweep
            // is redrawn, up to MAX_START_ATTEMPTS; every attempt is recorded.
            // A resumed chain's start is its resume state, not a draw.
            let mut start_vec = chain_vecs[chain_id].clone();
            let mut attempt = 0usize;
            let result = loop { match run_pgas_with_plan(
                compiled,
                &structural_est,
                &config.parameter_plan,
                &priors,
                start_vec.as_slice(),
                &pgas_config,
                &observations,
                &obs_model,
                chain_seed,
                Some(&progress_cb),
                Some(&|e: PgasEvent| task.live_line(&chain_event_text(chain, &e))),
                resume_states[chain_id].clone(),
                config_hash.clone(),
            ) {
                Ok(r) => break r,
                Err(sim::error::SimError::NonFiniteChainStart {
                    log_posterior, transition, observation, ivp, log_prior, init,
                }) if can_redraw && resume_states[chain_id].is_none()
                    && attempt + 1 < super::chain_starts::MAX_START_ATTEMPTS =>
                {
                    let reason = format!(
                        "initial complete-data log-posterior is {}, still non-finite after \
                         the first trajectory update (transition {:.4}, observation {:.4}, \
                         ivp {:.4}; log prior {:.4}); {}",
                        log_posterior, transition, observation, ivp, log_prior, init);
                    let values: std::collections::HashMap<String, f64> = config
                        .layout.estimated().iter()
                        .map(|spec| (spec.name.clone(), start_vec.as_slice()[spec.index]))
                        .collect();
                    retry_rejected.lock().unwrap().push(super::chain_starts::RejectedStart {
                        chain_id, attempt, values, reason: reason.clone(), ess: None,
                    });
                    out.say(format_args!(
                        "  chain {}: start {} of {} refused ({}); drawing another",
                        chain, attempt + 1, super::chain_starts::MAX_START_ATTEMPTS,
                        reason));
                    attempt += 1;
                    let redrawn = super::runner::redraw_chain_start_for(
                        &config, estimate, starts, n_chains, chain_id, config.starts_seed, attempt,
                    )?;
                    retry_rejected.lock().unwrap().extend(redrawn.rejected);
                    start_vec = config.layout.instantiate(&redrawn.start, &super::layout::GridPoint::empty())
                        .map_err(|e| format!("pgas chain {}: {e}", chain))?;
                    retry_accepted.lock().unwrap()[chain_id] = Some(redrawn.start);
                    continue;
                }
                // The chain's starting pair has non-finite complete-data
                // log-posterior and did not recover on its first trajectory
                // update. The policy (`SimError::NonFiniteChainStart`) is to
                // refuse such a chain rather than record a chain that has not
                // reached finite posterior density. Skip it with a loud
                // `BadInit` diagnostic (collector + stderr) — never silently —
                // and let the survivors finish.
                Err(sim::error::SimError::NonFiniteChainStart {
                    log_posterior, transition, observation, ivp, log_prior, init,
                }) => {
                    // Unconditionally. A chain refused on its only
                    // attempt — the whole of the point rules, which do not
                    // redraw — is as refused as one refused after three, and
                    // this is the only channel by which `chain_starts.tsv`
                    // learns the chain never ran.
                    retry_refused.lock().unwrap().push(chain_id);
                    // The reason names where X₀ came from, because a
                    // refusal after a successful unconditional initialization
                    // and a refusal after a failed one are different findings —
                    // only the second is an initialization failure. Neither ever
                    // claims p(y | θ) = 0.
                    let tried = if attempt > 0 {
                        format!("none of {} starts drawn under `starts = {}` could run; the last: ",
                            attempt + 1, starts.rule.spelled())
                    } else if matches!(
                        starts.rule,
                        super::starts::ChainStarts::Spread(super::starts::Spread::FromTable { .. })
                    ) {
                        format!("from_table row {chain_id}: ")
                    } else {
                        String::new()
                    };
                    let reason = format!(
                        "{}initial complete-data log-posterior is {}, still \
                         non-finite after the first trajectory update \
                         (log-likelihood terms: transition {:.4}, observation \
                         {:.4}, ivp {:.4}; log prior {:.4}); {}",
                        tried, log_posterior, transition, observation, ivp, log_prior, init);
                    // The structured half of that prose. `init`'s Display
                    // renders from these same records, so the sentence a user
                    // reads and the fields a tool parses cannot disagree — and a
                    // consumer never has to regex `reason` to recover which
                    // measurement refused.
                    let attempts = init
                        .fallback()
                        .map(|fb| fb.attempts().to_vec())
                        .unwrap_or_default();
                    // Report the start this chain ran from, not the
                    // configured one. `start_vec` is the vector handed to
                    // `run_pgas` above (a redraw, after a refused attempt),
                    // and the retry outcome rewrites `chain_starts.tsv` with
                    // it, so the diagnostic and the file name the same numbers.
                    let params: std::collections::BTreeMap<String, f64> =
                        config.layout.estimated().iter()
                            .map(|spec| (
                                spec.name.clone(),
                                start_vec.as_slice()[spec.index],
                            ))
                            .collect();
                    collector.push(DiagnosticKind::BadInit {
                        // The chain's number, as the stderr line below and
                        // every other artifact name it.
                        chain_id, params, reason: reason.clone(), attempts,
                    });
                    out.say(format_args!("  chain {}: {} — {}",
                        chain, crate::out::paint::stderr().paint("✗ BadInit", Style::Err), reason));
                    // And in `progress.json`, where a watcher sees it
                    // now rather than when the method ends. The short tag is the
                    // machine-readable half of the same finding the `BadInit`
                    // diagnostic carries in full.
                    heartbeat.chain(chain_id, io::progress::ChainState::Refused {
                        reason: io::progress::RefusedReason::NonFiniteStart,
                    });
                    // The bar is cleared in the post-loop finish; the skip
                    // is already loud on stderr above.
                    return Ok(None);
                }
                Err(e) => {
                    return Err(format!("pgas chain {} error: {}", chain, e));
                }
            } };

            // Save resume state for future --resume
            super::resumed_chain::write_resume_state(files, chain, &result.resume_state)
                .map_err(|e| format!("pgas chain {}: {e}", chain))?;

            // Write this chain's posterior latent trajectories: one tidy/long
            // `trajectories.tsv` (all saved draws stacked, leading `chain draw
            // time [date]` id columns) + a `trajectories.json` manifest.
            // This chain's restart states: appended to its base's file by a
            // resumed chain, as `trajectories.tsv` is.
            let restart_name = format!("{}/{}", chain.dir_name(), super::restart_states::RESTART_STATES_TSV);
            let rows = restart_rows.into_inner();
            let restart_written = if is_resuming && files.opened(&restart_name) {
                files.append(&restart_name).and_then(|f| f.write_all(rows.as_bytes()))
            } else {
                files.create(&restart_name).and_then(|f| {
                    f.write_all(restart_layout.header(&traj_model_hash, t_start).as_bytes())?;
                    f.write_all(rows.as_bytes())
                })
            };
            restart_written.map_err(|e| format!("pgas chain {}: {}", chain, e))?;
            chain_restarts.lock().unwrap()[chain_id] = restart_counts.get();

            let draws = saved_draws.into_inner();
            let tsv_name = format!("{}/trajectories.tsv", chain.dir_name());
            let tsv_path = chain_dir.join("trajectories.tsv");
            // A resumed chain's file already holds its base's paths; the new
            // segment's are appended under the same header, so the file is the
            // whole chain's (`resumed_chain`).
            let inherited_saved = if is_resuming {
                super::resumed_chain::inherited_saved_sweeps(&tsv_path, boundary[chain_id])
                    .map_err(|e| format!("pgas chain {}: {}", chain, e))?
            } else {
                Vec::new()
            };
            // The sweeps a path was actually written for (the adapter
            // skips an incoherent record, so this is not the stride re-derived).
            chain_saved_sweeps.lock().unwrap()[chain_id] = inherited_saved.iter().copied()
                .chain(draws.iter().map(|d| d.draw)).collect();
            let date_origin = traj_date_origin.as_ref()
                .map(|(o, u)| (o.as_str(), u.as_str()));
            if !draws.is_empty() {
                let written = if is_resuming && files.opened(&tsv_name) {
                    let existing = std::fs::read(&tsv_path)
                        .map_err(|e| format!("cannot read {}: {e}", tsv_path.display()));
                    existing.and_then(|existing| io::trajectories::append_trajectories_tsv(
                        &existing, files.append(&tsv_name)?, &draws, traj_columns, date_origin,
                        &traj_model_hash, "pgas", Granularity::Substep,
                    ))
                } else {
                    files.create(&tsv_name).and_then(|f| write_trajectories_tsv(
                        f, &draws, traj_columns, date_origin,
                        &traj_model_hash, "pgas", Granularity::Substep,
                    ))
                };
                written.map_err(|e| format!("pgas chain {}: {}", chain, e))?;

                // The writer above already validated every draw's shape, so a
                // refusal here is a defect, not a data condition.
                let flat = super::latent_convergence::ChainPaths::from_draws(&draws, traj_columns)
                    .map_err(|e| format!("pgas chain {}: {}", chain, e))?;
                chain_paths.lock().unwrap()[chain_id] = flat;
            }
            if files.opened(&tsv_name) {
                let manifest = TrajManifest {
                    method: "pgas".to_string(),
                    granularity: Granularity::Substep,
                    n_chains: 1,
                    n_draws: inherited_saved.len() + draws.len(),
                    columns: {
                        // Id + time columns, then data columns, in emit order.
                        let mut cols = io::trajectories::id_column_names(date_origin.is_some());
                        cols.extend(traj_columns.data_column_names());
                        cols
                    },
                    model_hash: traj_model_hash.clone(),
                    // PGAS draws are conditioned smoother paths X|θ,y; their
                    // `inc_<stream>` is conditioned incidence, not the
                    // free-forward posterior-predictive a `simulate --obs` run
                    // produces.
                    conditioned: true,
                    // PGAS ancestor sampling mitigates filter-smoother
                    // degeneracy, so no early-time degeneracy caveat.
                    degeneracy_caveat: false,
                    n_trajectories,
                    // Best-effort: a sibling forward posterior-predictive obs
                    // file isn't produced by `fit`, so none is recorded here.
                    // (`simulate --obs` on the posterior draws would produce it.)
                    predictive_obs_file: None,
                    calendar: traj_calendar,
                };
                let _ = manifest.to_text()
                    .and_then(|t| files.put(&format!("{}/trajectories.json", chain.dir_name()), t.as_bytes()));
            }

            let chain_elapsed = chain_start.elapsed();
            out.say(format_args!("  chain {} done: {:.1}s, acceptance: [{}]",
                chain,
                chain_elapsed.as_secs_f64(),
                config.layout.estimated().iter().zip(&result.acceptance_rates)
                    .map(|(p, &r)| format!("{}={:.0}%", p.name, r * 100.0))
                    .collect::<Vec<_>>().join(", ")));

            // Surface per-chain NUTS diagnostics so the post-loop
            // diagnostic-collector pass can construct DivergentTransitions /
            // MaxTreeDepthHits variants. Mutex contention is negligible
            // (n_chains writes total).
            {
                let mut nd = chain_nuts.lock().unwrap();
                nd[chain_id] = ChainNutsDiag {
                    n_divergent_post_burn:    result.n_divergent_post_burn,
                    n_max_treedepth_post_burn: result.n_max_treedepth_post_burn,
                };
            }

            // This chain's representative (θ, x) pair for the
            // cross-chain compatibility matrix. Both from the end-of-run chain
            // state, i.e. the same sweep — see the declaration.
            {
                let mut fd = chain_final_draw.lock().unwrap();
                fd[chain_id] = Some((
                    result.resume_state.params.clone(),
                    result.final_trajectory.clone(),
                ));
            }

            // This chain ran its sweeps. Any other error instead returns
            // `Err` above and takes the whole fit down, so the chain is
            // left saying `running` and the artifact goes stale with the run —
            // which is the honest report for a fit that died.
            heartbeat.chain(chain_id, io::progress::ChainState::Completed);
            Ok(Some((chain_id, result.sweeps, result.acceptance_rates)))
        });

    // Clear all chain bars now that the parallel phase is done (`Task::finish`
    // consumes, so it can't run on the per-chain borrow inside the loop). Done
    // before the `?` unwrap so a chain error still clears the bars. The
    // `acceptance rates:` report below carries the per-chain summary.
    for t in bars { t.finish(); }

    // Unwrap results (propagate first error), dropping the chains that were
    // refused at their start. From here on `all_results` holds only
    // chains that actually sampled, so every downstream number — draws.tsv,
    // R̂/ESS, the MAP `fit_state` — is over survivors alone.
    let all_results: Vec<(usize, Vec<PGASSweep>, Vec<f64>)> = all_results
        .into_iter()
        .collect::<Result<Vec<_>, String>>()?
        .into_iter()
        .flatten()
        .collect();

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

    // Skip + continue: surface "ran K of N chains" so the user knows the
    // downstream R̂/ESS exclude the skipped chains. This line is what tells a
    // user that a bad start was skipped rather than silently dropped. Mirrors
    // PMMH (`pmmh.rs`).
    let n_good_chains = all_results.len();
    if n_good_chains < n_chains {
        out.say(format_args!("\n{} \
                   ({} skipped via BadInit; see diagnostics below)",
            crate::out::paint::stderr().paint(&format!("ran {n_good_chains} of {n_chains} chains"), Style::Warn),
            n_chains - n_good_chains));
    }

    // Every chain was refused at its start — there is no posterior to pool.
    // Render and persist the per-chain `BadInit` diagnostics and bail, rather
    // than falling through to an `.expect()` on an empty result set.
    // `InitialLoglikInfinite` rides along because it is the finding the
    // samplers' whole-fit backstop raises when no chain reached a finite
    // value, and consumers look for it.
    if all_results.is_empty() {
        collector.push(DiagnosticKind::InitialLoglikInfinite);
        // The reason and the remedies come from the one string the other two
        // all-chains-refused errors also carry (pmmh's init-eval refusal,
        // IF2's watchdog bail). This message keeps its own first sentence,
        // because what was refused
        // here is specific: a complete-data log-posterior that stayed
        // non-finite through the trajectory update, not a filter degeneracy.
        let reason = format!(
            "pgas method `{}`: all {} chain(s) were refused at their starting \
             point — the complete-data log-posterior is non-finite for every \
             one and stayed non-finite through its first trajectory update, so \
             no chain could move. See `diagnostics.json` for the per-chain \
             `bad_init` entries and `chain_starts.tsv` for the starts they \
             name. {}",
            method_name, n_chains,
            super::chain_starts::UNSCOREABLE_START_ADVICE);
        // Returning the reason is enough: the heartbeat's owner records it as
        // the method's terminal `failed` state in `progress.json`, beside the
        // per-chain block that already shows every chain refused.
        return Err(reason);
    }

    let elapsed = t0.elapsed();

    // A resumed chain's retained draws from its base, read back from the
    // leaf's own trace (`resumed_chain`): R̂, ESS, `draws.tsv` and the
    // saved-path counts are over the whole chain the leaf holds, not the
    // sweeps this call ran. `None` for a chain that did not resume.
    let param_names: Vec<String> = config.layout.estimated().iter().map(|s| s.name.clone()).collect();
    let inherited: Vec<Option<super::resumed_chain::InheritedDraws>> = all_results.iter()
        .map(|(chain_id, _, _)| -> Result<_, String> {
            if resume_states[*chain_id].is_none() {
                return Ok(None);
            }
            super::resumed_chain::inherited_draws(
                &ChainIndex(*chain_id).dir_in(files.folder()).join("trace.tsv"),
                "sweep", boundary[*chain_id], burn_in, thin, &param_names,
            ).map(Some)
        })
        .collect::<Result<_, String>>()?;

    // Compute diagnostics
    let diagnostics = compute_diagnostics(&all_results, &inherited, config.layout.estimated());

    // Report. The healthy band is kernel-specific: NUTS targets ~0.8, so the
    // random-walk band would report every well-tuned NUTS fit as unhealthy —
    // one severity:error per parameter — and bury real failures. The band,
    // the predicate and the message all come from `AcceptanceKernel`, and the
    // same `nuts_active` predicate the sampler used picks the kernel. A block
    // update (identical rate on every parameter) is reported once per chain,
    // not once per parameter.
    let kernel = theta_move_kernel(use_nuts, config.compiled.as_ref());
    let n_post_burn = n_sweeps.saturating_sub(burn_in);
    // A chain whose retained draws are one parameter vector took no
    // step after burn-in. Said once, as its own finding, before the rates: its
    // acceptance rate counts the warm-up sweeps (a chain that moved on 7 of
    // its first 10 sweeps and never after reads 12%) and so is not raised for
    // it, and under NUTS neither is its divergence count, which this carries.
    for ((chain_id, sweeps, _), base) in all_results.iter().zip(&inherited) {
        if !diagnostics.is_frozen(*chain_id) {
            continue;
        }
        let n_draws = base.as_ref().map_or(0, |b| b.index.len()) + sweeps.len();
        let sampler = match kernel {
            sim::inference::diagnostic::AcceptanceKernel::Nuts => FrozenSampler::Nuts {
                step_size: sweeps.last().map(|s| s.nuts.step_size),
                n_divergent: chain_nuts.lock().unwrap()[*chain_id].n_divergent_post_burn,
            },
            sim::inference::diagnostic::AcceptanceKernel::RandomWalk => FrozenSampler::RandomWalk,
        };
        out.finding(DiagnosticKind::ChainFrozen {
            chain_id: *chain_id, n_draws, burn_in, n_steps: n_post_burn, sampler,
        });
    }
    // The table is drawn at the end of the run from the recorded rates
    // (`report::render::pgas_acceptance_table`); the findings are pushed here.
    for &(chain_id, _, ref rates) in &all_results {
        if diagnostics.is_frozen(chain_id) {
            continue;
        }
        let block_update = rates.len() > 1
            && rates.windows(2).all(|w| (w[0] - w[1]).abs() < 1e-12);
        if block_update {
            if let Some(d) = rates.first()
                .and_then(|&r| sim::inference::diagnostic::acceptance_diagnostic(
                    Some(chain_id), r, None, kernel))
            {
                out.finding(d);
            }
        } else {
            for (p, &r) in config.layout.estimated().iter().zip(rates) {
                if let Some(d) = sim::inference::diagnostic::acceptance_diagnostic(
                    Some(chain_id), r, Some(p.name.clone()), kernel)
                {
                    out.finding(d);
                }
            }
        }
    }

    // Chains that began at one point agree by construction, so no
    // R̂ over them is a verdict — `fit summary` reports it as not assessed
    // and this block, printed at the end of the
    // same run, has to say the same thing rather than a number and a glyph.
    // Same predicate as the read side (`method_result::point_start`): a
    // point rule, two chains or more.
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

    // Each chain's mean `obs_ll` against the other chains',
    // computed once here from the traces the chains have closed, over each
    // chain's retained draws, and recorded in the summary for every reader. A
    // chain that differs beyond its Monte Carlo error is a finding.
    let chain_logliks = super::chain_diagnostics::recorded_chain_loglik_agreement(
        files.folder(),
        LoglikType::CompleteData,
        all_results.iter().zip(&inherited).map(|((c, sweeps, _), base)| {
            (ChainIndex(*c), base.as_ref().map_or(0, |b| b.index.len()) + sweeps.len())
        }),
    );
    for kind in chain_logliks.iter().flat_map(|a| a.findings()) {
        out.finding(kind);
    }

    // Trajectory renewal resolved in time, pooled over the retained
    // post-burn-in sweeps of every surviving chain. Printed unconditionally,
    // and beside the aggregate rather than instead of it: the aggregate's last
    // term is structurally near 1, so a run whose early path is frozen still
    // averages a healthy-looking third. `as_accept` is on the same block
    // because the two are only legible together — the profile says where the
    // path is stuck, the acceptance rate says whether the ancestor splice is
    // contributing anything.
    let path_renewal = {
        let mut acc = super::path_renewal::PathRenewalAccum::new();
        for (_, sweeps, _) in &all_results {
            acc.add_chain(sweeps.iter().map(|s| &s.csmc_diag));
        }
        acc.finish()
    };
    // Drawn at the end of the run from `pgas_summary.json`'s copy
    // (`report::render`), after the verdict and the tables.

    // The conditional filter's ESS at every observation, pooled over
    // the same retained sweeps. Printed directly under the renewal profile:
    // renewal says whether the path moved, this says how many particles the
    // move had to choose from at each observation — and it is the reading
    // `min_alive` cannot give, because a finite weight can be negligible. The
    // whole per-chain profile goes to a table; the block carries the pooled
    // summary and the starved observations, worst first.
    let filter_ess = {
        let mut acc = super::filter_ess::FilterEssAccum::new(
            n_particles,
            config.observations.iter().map(|o| o.time).collect(),
        );
        for (chain_id, sweeps, _) in &all_results {
            acc.add_chain(*chain_id, sweeps.iter().map(|s| &s.csmc_diag.weight_collapse))?;
        }
        acc.finish()
    };
    if let Some(fe) = &filter_ess {
        fe.write_tsv(files.create(super::filter_ess::FILTER_ESS_TSV)?)?;
    }

    // R̂/ESS of every latent state at every substep across the chains' saved
    // paths, drawn at the end of the run directly under the renewal profile so
    // the two rows of tenths read together: renewal says where the sampler did
    // not move, this says whether the chains disagree about the states it did
    // not move. A refusal (one chain with paths, fewer than four saved paths)
    // omits the block from the summary, never nulls it; the end of the run
    // says why.
    let latent_convergence = {
        // A resumed leaf's paths span its base's sweeps too, so they are read
        // back from the whole-chain files rather than taken from this call's.
        let blocks: Vec<super::latent_convergence::ChainPaths> = if resume {
            super::latent_convergence::read_method_paths(files.folder())?
                .map(|(blocks, _)| blocks)
                .unwrap_or_default()
        } else {
            chain_paths.into_inner().unwrap().into_iter().flatten().collect()
        };
        match super::latent_convergence::latent_convergence(
            &blocks, &traj_columns.data_column_names(),
        ) {
            Ok(lc) => {
                lc.write_tsv(files.create(super::latent_convergence::LATENT_CONVERGENCE_TSV)?)?;
                Some(lc)
            }
            Err(_) => None,
        }
    };

    // NUTS diagnostics surfaced from PGASResult fields. Thresholds:
    //   - DivergentTransitions: any post-burn-in divergence (Stan
    //     convention). Matters for posterior validity, not just
    //     adaptation.
    //   - MaxTreeDepthHits: > 5% of post-burn-in sweeps (Stan).
    let nuts_diag = chain_nuts.lock().unwrap();
    for chain_id in 0..n_chains {
        let nd = &nuts_diag[chain_id];
        // A frozen chain's divergences are in its `ChainFrozen` finding.
        if nd.n_divergent_post_burn > 0 && !diagnostics.is_frozen(chain_id) {
            collector.push(DiagnosticKind::DivergentTransitions {
                n_divergent: nd.n_divergent_post_burn,
                n_sweeps:    n_post_burn,
            });
        }
        if n_post_burn > 0 {
            let pct = nd.n_max_treedepth_post_burn as f64 / n_post_burn as f64 * 100.0;
            if pct > 5.0 {
                collector.push(DiagnosticKind::MaxTreeDepthHits {
                    n_hits:    nd.n_max_treedepth_post_burn,
                    n_sweeps:  n_post_burn,
                    pct,
                    max_depth: pgas_opts.max_tree_depth,
                });
            }
        }
    }
    drop(nuts_diag);

    // CSMC diagnostics from each chain's post-burn-in sweeps:
    //   - DegenerateAncestorSampling: pct > 10%.
    //   - LowTrajectoryRenewal: < 10% mean post-burn-in (canonical PGAS
    //     "stuck reference trajectory" signal).
    // Aggregated across post-burn-in sweeps within a chain (per-sweep
    // would generate noise; the aggregate is the actionable signal).
    for (_chain_id, sweeps, _rates) in &all_results {
        if sweeps.is_empty() { continue; }
        let mut total_n_degenerate: usize = 0;
        let mut total_n_substeps:   usize = 0;
        let mut renewal_sum:        f64   = 0.0;
        let mut renewal_n:          usize = 0;
        // Sweeps whose filter weights collapsed at some observation
        // window, and the windows they collapsed at. Counted separately from
        // `n_degenerate` above because the two are different vectors and
        // different failures — that one is the ancestor weights (no particle
        // could reach the reference), this one is the filter weights (no
        // particle could explain the data).
        let mut collapsed_sweeps:   usize = 0;
        let mut collapsed_windows:  usize = 0;
        for sw in sweeps {
            total_n_degenerate += sw.csmc_diag.n_degenerate;
            total_n_substeps   += sw.csmc_diag.n_substeps;
            renewal_sum        += sw.csmc_diag.trajectory_renewal;
            renewal_n          += 1;
            if sw.csmc_diag.weight_collapse.n_windows > 0 {
                collapsed_sweeps  += 1;
                collapsed_windows += sw.csmc_diag.weight_collapse.n_windows;
            }
        }
        if total_n_substeps > 0 {
            let pct = total_n_degenerate as f64 / total_n_substeps as f64 * 100.0;
            if pct > 10.0 {
                collector.push(DiagnosticKind::DegenerateAncestorSampling {
                    pct,
                    n_degenerate: total_n_degenerate,
                    n_substeps:   total_n_substeps,
                });
            }
        }
        if renewal_n > 0 {
            let mean_renewal = renewal_sum / renewal_n as f64;
            if mean_renewal < 0.10 {
                collector.push(DiagnosticKind::LowTrajectoryRenewal {
                    renewal: mean_renewal,
                });
            }
        }
        // No percentage threshold, unlike the two above: one sweep that
        // searched and found nothing is already a sweep whose result carries no
        // information about the data, and there is no rate below which that
        // stops being worth saying.
        if collapsed_sweeps > 0 {
            collector.push(DiagnosticKind::FilterWeightCollapse {
                n_sweeps: collapsed_sweeps,
                n_total_sweeps: sweeps.len(),
                n_windows: collapsed_windows,
            });
        }
    }

    // The coalescence finding, keyed on the shape of the renewal
    // profile rather than its level — pushed once for the method, over the same
    // pooled profile printed above and written into the summary, so the message
    // and the artifact cannot show a reader different numbers. It is a
    // `Severity::Warning` at any gradient and gates nothing: the profile is the
    // diagnostic, and this only points at it.
    if let Some(d) = path_renewal.as_ref().and_then(|pr| pr.coalescence_finding()) {
        collector.push(d);
    }

    // The starvation finding, once per method over the pooled profile
    // printed above and written into the summary. A warning that gates
    // nothing: the profile is the diagnostic, this points at it.
    if let Some(d) = filter_ess.as_ref().and_then(|fe| fe.summary.starvation_finding()) {
        collector.push(d);
    }

    // Write summary JSON. The saved-vs-forkable counts go in with it,
    // measured from the sweeps each chain wrote rather than re-derived from the
    // stride, so the artifact records what happened.
    let saved_sweeps = chain_saved_sweeps.into_inner()
        .expect("no chain panicked while holding the saved-sweeps lock");
    let retained_sweeps: Vec<(usize, Vec<usize>)> = all_results.iter().zip(&inherited)
        .map(|((chain_id, sweeps, _), base)| {
            (*chain_id, base.iter().flat_map(|b| b.index.iter().copied())
                .chain(sweeps.iter().map(|s| s.sweep)).collect())
        })
        .collect();
    let saved_paths = SavedPathCounts::measure(&retained_sweeps, &saved_sweeps);
    let restarts = chain_restarts.into_inner()
        .expect("no chain panicked while holding the restart-count lock");
    write_summary(files, &all_results, kernel, thin, &traj_plan, &saved_paths, &restarts,
        n_trajectories, &diagnostics, withheld.as_ref(), chain_logliks.as_ref(), path_renewal.as_ref(),
        filter_ess.as_ref().map(|fe| &fe.summary), latent_convergence.as_ref())?;
    // The chains' wall time is a property of this execution, not of the
    // result: it goes to the execution record (`fit::execution`), outside the
    // leaf's manifest, where the end-of-run `pgas complete in …` line reads it.
    out.record_sampling(super::execution::Sampling::Chains { seconds: elapsed.as_secs_f64() });

    // No-op resume: every chain already reached the target sweep count
    // before this invocation. There are no new sweeps to aggregate
    // and the on-disk fit_state.toml from the prior invocation is
    // still authoritative. Exit cleanly without re-aggregating.
    let any_new_sweeps = all_results.iter().any(|(_, sweeps, _)| !sweeps.is_empty());
    if !any_new_sweeps {
        out.say("\npgas: --resume found all chains at the target sweep \
            count. Nothing to do.");
        return Ok((boundary, reparam_validation));
    }

    // Write fit_state.toml with best params
    let best_chain = all_results.iter()
        .max_by(|a, b| {
            let best_ll_a = a.1.iter().map(|s| s.log_complete_data_ll)
                .fold(f64::NEG_INFINITY, f64::max);
            let best_ll_b = b.1.iter().map(|s| s.log_complete_data_ll)
                .fold(f64::NEG_INFINITY, f64::max);
            best_ll_a.total_cmp(&best_ll_b)
        })
        .expect("any_new_sweeps guard ensures non-empty");

    let best_sweep = best_chain.1.iter()
        .max_by(|a, b| a.log_complete_data_ll.total_cmp(&b.log_complete_data_ll))
        .expect("any_new_sweeps guard ensures non-empty");

    // Whole-fit backstop: the best complete-data log-likelihood across every
    // surviving chain's retained sweeps is non-finite → not one chain
    // recorded a finite anchor, so the run would otherwise write a
    // degenerate fit_state (best loglik `-inf`) and exit 0. `best_sweep`
    // is the maximum over this call's retained sweeps, so
    // `no_finite_anchor(best)` holds exactly when none of them is finite;
    // a single finite sweep anywhere makes it finite and the fit proceeds.
    //
    // The chain-start refusal catches a chain whose start stays non-finite
    // through its first sweep, and the `is_empty` guard above handles the
    // all-refused run. This backstop covers the rest: a chain that starts
    // finite and records only non-finite retained sweeps.
    if sim::inference::no_finite_anchor(best_sweep.log_complete_data_ll) {
        collector.push(DiagnosticKind::InitialLoglikInfinite);
        return Err(format!(
            "pgas: all {} chain(s) reached no finite complete-data \
             log-likelihood (best = {}). The reachable surface is `-inf` at \
             every evaluated θ. Most often the starting values sit in an \
             impossible region — check those first (try `--starts lhs`, or \
             `starts = \"lhs\"` under `[method]`, or a different start); less \
             often the data are impossible under this model, or a recoverable \
             error fires at every θ. Also check the observation \
             model and parameter bounds.",
            n_chains, best_sweep.log_complete_data_ll));
    }

    let mut start_values = std::collections::BTreeMap::new();
    for spec in config.layout.estimated() {
        start_values.insert(spec.name.clone(), best_sweep.params[spec.index]);
    }
    for (name, val) in config.layout.fixed_named() {
        start_values.insert(name.to_string(), val);
    }
    let mut best_loglik = best_sweep.log_complete_data_ll;
    let mut best_chain_id = best_chain.0;
    // A resumed chain's best retained sweep may be its base's: the base's
    // `fit_state.toml` records the best over every sweep it retained, so the
    // larger of the two is the best over the whole chain.
    let prior: Option<FitState> = match resume_base {
        Some(base) => Some(FitState::load_input(&base.to_string_lossy())
            .map_err(|e| format!("--resume: cannot read the base's fit_state.toml: {e}"))?),
        None => None,
    };
    if let Some(prior) = &prior {
        if prior.best_loglik > best_loglik {
            best_loglik = prior.best_loglik;
            best_chain_id = prior.best_chain.0;
            start_values = prior.start_values.clone();
        }
    }
    let acceptance_rate = best_chain_acceptance(
        best_chain_id, &all_results, &inherited, prior.as_ref());

    let state = FitState {
        method: method_name.to_string(),
        seed,
        input_hash: None,
        camdl_version: Some(crate::version::VERSION_SHORT.into()),
        best_loglik,
        initial_loglik: f64::NEG_INFINITY,
        best_chain: ChainIndex(best_chain_id),
        n_chains,
        // `None` unless a chain was skipped, so a healthy fit's
        // `fit_state.toml` carries no such key. Same convention as PMMH.
        n_good_chains: if n_good_chains < n_chains { Some(n_good_chains) } else { None },
        start_values,
        loglik_type: Some(LoglikType::CompleteData),
        acceptance_rate,
        // Bayesian method, no IF2-style Â (chain agreement).
        tail_chain_agreement: std::collections::BTreeMap::new(),
        initial_state_params: Vec::new(),
        chain_logliks: Vec::new(),
        chain_eval_logliks: Vec::new(),
        chain_eval_ids: Vec::new(),
        chain_eval_ses: Vec::new(),
        // Bayesian path — compound gate doesn't apply to PGAS.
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
        // PGAS runs no Richardson dt-check: the PF-based check is wired
        // on the IF2 path, the ODE one on `mh` and the NLopt methods.
        dt_check: None,
        // PGAS conditions on a latent path rather than accepting on a
        // marginal likelihood estimate, so it runs no PF-variance preflight and
        // has no spread to record.
        pf_noise: None,
        optimizer_convergence: None,
        chain_loglik_agreement: None,
    };
    state.save(files)?;

    // Write draws.tsv: complete-M posterior draws (all params, estimated + fixed)
    // Post-burn-in, thinned draws from all chains combined.
    {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(
            files.create("draws.tsv").map_err(|e| format!("cannot create draws.tsv: {e}"))?
        );

        // Header: all model parameter names (estimated first, then fixed)
        let mut all_names: Vec<String> = config.layout.estimated().iter()
            .map(|s| s.name.clone()).collect();
        let fixed_pairs = config.layout.fixed_named();
        let fixed_names: Vec<String> = fixed_pairs.iter()
            .map(|(n, _)| (*n).to_string())
            .collect();
        all_names.extend(fixed_names.iter().cloned());
        // Leading `chain` `draw` key columns so each posterior draw is
        // joinable to its smoothed `trajectories.tsv` path (which keys on the
        // same (chain, sweep)). The shared draws loader strips these back out, so
        // readers see param-only rows.
        writeln!(f, "chain\tdraw\t{}", all_names.join("\t")).unwrap();

        // Fixed values (constant across all draws)
        let fixed_vals: Vec<f64> = fixed_pairs.iter().map(|(_, v)| *v).collect();

        let mut n_draws = 0usize;
        for ((chain_id, sweeps, _), base) in all_results.iter().zip(&inherited) {
            // A resumed chain's base draws first, in sweep order, then this
            // call's: the chain's rows are the whole chain, numbered by sweep.
            if let Some(base) = base {
                for (sweep, est) in base.index.iter().zip(&base.values) {
                    let mut vals: Vec<String> = est.iter().map(|v| format!("{:.17e}", v)).collect();
                    vals.extend(fixed_vals.iter().map(|v| format!("{:.17e}", v)));
                    writeln!(f, "{}\t{}\t{}", chain_id, sweep, vals.join("\t")).unwrap();
                    n_draws += 1;
                }
            }
            // `sweeps` is already the post-burn-in, thinned set — the sim-side
            // recorder applies `burn_in` + `thin` when it builds it
            // (`sim/inference/pgas.rs`: `sweep >= burn_in && (sweep - burn_in) %
            // thin == 0`). Write every retained draw. Re-applying burn_in/thin
            // here (indexing the already-retained list by position) would
            // filter the posterior twice, dropping retained draws and
            // desyncing `draws.tsv` from the R̂/ESS computed over the full
            // retained set.
            //
            // Each row leads with `(chain, sweep)` — `sweep.sweep` is the draw's
            // true 0-based sweep index (recorded on the draw, not re-derived), so
            // it joins to the same (chain, sweep) in `trajectories.tsv`.
            for sweep in sweeps {
                let mut vals: Vec<String> = config.layout.estimated().iter()
                    .map(|spec| format!("{:.17e}", sweep.params[spec.index]))
                    .collect();
                vals.extend(fixed_vals.iter().map(|v| format!("{:.17e}", v)));
                // `chain` is the chain's number — the same key as
                // `trajectories.tsv`'s `PosteriorDraw.chain` (the join key) and
                // the `N` of its `chain_N/` directory.
                writeln!(f, "{}\t{}\t{}", chain_id, sweep.sweep, vals.join("\t")).unwrap();
                n_draws += 1;
            }
        }
        // Explicit flush: BufWriter swallows write errors on drop, which would
        // silently truncate draws.tsv if the disk filled during the final drain.
        f.flush()
            .map_err(|e| format!("cannot write draws.tsv: {e}"))?;
        drop(f);
        out.say(format_args!("  draws.tsv: {} posterior samples (all {} params)", n_draws, all_names.len()));
    }

    // Persist the findings; the end of the run prints them once, merged.
    super::write_diagnostics(&collector, files)?;

    // `cross_chain_compat.json`, beside `diagnostics.json`: the
    // cross-chain path/parameter compatibility matrix `M[i][j] = log p(x_j |
    // θ_i)`, which separates augmentation locking (each chain pinned to its own
    // path) from the marginal posterior genuinely having several modes. Purely
    // read-only — k² evaluations of the density the sampler already ran, after
    // every draw is written, consuming no randomness.
    write_cross_chain_compat(
        out,
        &config, dt, &all_results, chain_final_draw.into_inner().unwrap(), files);

    // The completion line and the best sweep's log-likelihood are drawn at
    // the end of the run from the execution record's `sampling_seconds` and
    // `fit_state.toml`'s `best_loglik` / `best_chain` (`report::render`).

    // Clean terminal — all output (pgas_summary.json with R̂/ESS,
    // diagnostics.json, draws.tsv) is written above, so the heartbeat's `Done`
    // is the consumer's cue that the final stats are ready to read.
    heartbeat.done();

    Ok((
        if resume { boundary } else { Vec::new() },
        reparam_validation,
    ))
}

/// What a chain's [`PgasEvent`] says, as the lines `fit run` shows while the
/// chains run: the first line names the chain, the rest are its detail. One
/// string, so the caller writes the block whole and two chains' blocks never
/// interleave line by line.
fn chain_event_text(chain: ChainIndex, event: &PgasEvent) -> String {
    let mut lines: Vec<String> = Vec::new();
    match event {
        PgasEvent::ReferenceStarting { n_particles } => {
            lines.push(format!("initializing reference trajectory (unconditional SMC pass, \
                       {} particles)...", n_particles));
        }
        PgasEvent::ReferenceDrawn { n_substeps, initial_first, source, seconds } => {
            lines.push(format!("reference: {} substeps, initial S={} — {} ({:.1}s)",
                n_substeps, initial_first, source, seconds));
        }
        PgasEvent::ReferenceDensity { components: sanity, params } => {
            // Distinguish the failure modes. -inf in the *transition*
            // term is a step_one/density-evaluator disagreement (a real bug).
            // -inf in the *observation* term is "this starting point is
            // incompatible with the data". This block only explains; the
            // chain-start refusal decides.
            if !sanity.total.is_finite() {
                if !sanity.transition.is_finite() {
                    lines.push(format!("BUG: simulate_reference trajectory has non-finite \
                              *transition* log-density at own params (transition_ll = {}).",
                              sanity.transition));
                    lines.push("This indicates a mismatch between step_one and \
                               log_transition_density_substep.".to_string());
                    lines.push("Run with CAMDL_TRACE_STEPS=1 for detailed per-substep \
                               diagnostics.".to_string());
                }
                if !sanity.observation.is_finite() {
                    lines.push(format!("WARNING: simulate_reference predicts observed data with \
                              probability 0 (observation_ll = {}).", sanity.observation));
                    lines.push("This is the data-vs-model side, NOT a step_one bug — the \
                               predicted trajectory at these starting parameters cannot \
                               explain the observed values.".to_string());
                    lines.push("Common cause: a discrete-event parameter (e.g. `tau`) is \
                               outside the simulation window, so the seeding mechanism \
                               never fires and predicted incidence is 0 while real data has \
                               cases. Adjust starting bounds, or rely on NUTS / MH to \
                               propose into a feasible region.".to_string());
                }
                lines.push("params used:".to_string());
                for (name, value) in params {
                    lines.push(format!("  {} = {}", name, value));
                }
                lines.push(format!("components: transition={:.1}, observation={:.1}, \
                           initial_state={:.1}",
                    sanity.transition, sanity.observation, sanity.initial_state));
            } else {
                lines.push(format!("simulate_reference LL sanity check: {:.1} (finite ✓)", sanity.total));
            }
        }
        PgasEvent::InitialLoglik { components, n_transitions, n_source_groups } => {
            lines.push(format!("initial complete-data ll: {:.1}", components.total));
            if !components.total.is_finite() {
                if !components.transition.is_finite() {
                    lines.push(format!("WARNING: initial *transition* log-density is non-finite \
                               (transition_ll = {}).", components.transition));
                    lines.push("This indicates a mismatch between step_one and \
                               log_transition_density_substep — run with \
                               CAMDL_TRACE_STEPS=1 for per-substep diagnostics.".to_string());
                }
                if !components.observation.is_finite() {
                    lines.push(format!("WARNING: initial *observation* log-density is non-finite \
                               (observation_ll = {}). The reference trajectory cannot \
                               explain the observed data at these starting parameters; \
                               NUTS / MH will propose into a feasible region if one exists.",
                               components.observation));
                }
                if !components.initial_state.is_finite() {
                    lines.push(format!("WARNING: initial *initial-state* log-density is \
                               non-finite (initial_state_ll = {}) — the reference \
                               trajectory's x0 has zero probability under the declared \
                               `init {{ }}` law at these starting parameters.",
                               components.initial_state));
                }
                lines.push(format!("components: transition={:.1}, observation={:.1}, \
                           initial_state={:.1}",
                    components.transition, components.observation, components.initial_state));
                lines.push(format!("Model has {} transitions, {} source groups",
                    n_transitions, n_source_groups));
            }
        }
        PgasEvent::NutsEnabled => {
            lines.push("NUTS enabled (gradient expressions found in IR)".to_string());
        }
        PgasEvent::TrajectoryWarmupStarting { sweeps } => {
            lines.push(format!("trajectory warm-up: {} CSMC-only sweeps", sweeps));
        }
        PgasEvent::TrajectoryWarmupProgress { sweep, of, log_lik } => {
            lines.push(format!("trajectory warm-up {}/{}: LL={:.1}", sweep, of, log_lik));
        }
        PgasEvent::TrajectoryWarmupDone { log_lik } => {
            lines.push(format!("trajectory warm-up complete: LL={:.1}", log_lik));
        }
        PgasEvent::MassMatrix { sweep, sds, correlations } => {
            let kind = if correlations.is_some() { "dense" } else { "diagonal" };
            lines.push(format!("{kind} mass matrix estimated (sweep {}):", sweep));
            for (name, sd) in sds {
                lines.push(format!("  {:12} sd={:.6}", name, sd));
            }
            if let Some(pairs) = correlations {
                // Each name cut to its first three bytes, as the line always has.
                let short = |n: &str| n[..3.min(n.len())].to_string();
                let cells: String = pairs.iter()
                    .map(|(a, b, r)| format!(" {}-{}={:.2}", short(a), short(b), r))
                    .collect();
                lines.push(format!("  correlations:{cells}"));
            }
        }
        PgasEvent::NutsAdapted { sweep, step_size } => {
            lines.push(format!("NUTS fully adapted (sweep {}):", sweep));
            lines.push(format!("  final step_size: {:.6}", step_size));
        }
        PgasEvent::RecoveredStart { log_lik } => {
            lines.push(format!("chain recovered from a non-finite start on its first \
                       trajectory update (complete-data ll: {:.1})", log_lik));
        }
        PgasEvent::BurnInEnd { proposals, trajectory_renewal, nuts } => {
            lines.push("proposal SD adapted (end of burn-in):".to_string());
            for p in proposals {
                lines.push(format!("  {:12} sd={:.6} acc={:.0}%", p.name, p.sd, p.acceptance * 100.0));
            }
            lines.push(format!("trajectory renewal: {:.1}%", trajectory_renewal * 100.0));
            // NUTS diagnostics (Stan-style warnings)
            if let Some(n) = nuts {
                if n.n_max_treedepth > 0 {
                    let pct_maxdepth = n.n_max_treedepth as f64 / n.sweeps as f64 * 100.0;
                    lines.push(format!("WARNING: {}/{} sweeps ({:.0}%) hit max_treedepth={}. \
                        Consider increasing max_treedepth or reparameterizing.",
                        n.n_max_treedepth, n.sweeps, pct_maxdepth, n.max_tree_depth));
                }
                if n.n_divergent > 0 {
                    lines.push(format!("WARNING: {} divergent transitions during burn-in. \
                        Consider reducing step size or reparameterizing.",
                        n.n_divergent));
                }
            }
        }
        PgasEvent::DegenerateAncestorSampling { n_degenerate, n_substeps } => {
            let pct = *n_degenerate as f64 / *n_substeps as f64 * 100.0;
            lines.push(format!("CSMC-AS: {}/{} substeps ({:.0}%) had degenerate ancestor sampling — \
                        reference trajectory is too far from particle cloud. \
                        Consider more particles or smaller parameter proposals.",
                        n_degenerate, n_substeps, pct));
        }
        PgasEvent::WeightCollapse {
            n_particles, n_windows, n_obs_substeps, first_substep, t, final_draw_fell_back,
        } => {
            lines.push(format!(
                "CSMC-AS: all {} particles scored zero observation density at {} of {} \
                 observation substeps this sweep, first at substep {} (t={:.1}). The weight \
                 vector there cannot be sampled: the following resample draws from a uniform \
                 distribution no particle earned{}. The sweep completed and carries \
                 `weight_collapse` on its diagnostics — a run of these is a run whose filter \
                 found no trajectory that explains the data at these parameters.",
                n_particles, n_windows, n_obs_substeps, first_substep, t,
                if *final_draw_fell_back {
                    ", and the sweep's final trajectory draw returned the reference by fallback"
                } else {
                    ""
                },
            ));
        }
    }
    let mut text = String::new();
    for (i, line) in lines.iter().enumerate() {
        if i == 0 {
            text.push_str(&format!("  chain {chain}: {line}"));
        } else {
            text.push_str("\n  ");
            text.push_str(line);
        }
    }
    text
}

// ── Cross-chain path/parameter compatibility ─────────────────────

/// Compute and write `cross_chain_compat.json`; the end of the run shows its
/// two derived numbers from the file (`report::render`).
///
/// Written for **PGAS and cSMC only** — a path-augmented sampler is the only
/// one that has an `x` to score. PMMH stores no path, so it writes no file at
/// all: an empty matrix there would read as "measured, found nothing" rather
/// than "the question does not apply".
///
/// `all_results` is the surviving-chain list in `chain_id` order, so the rows
/// of `M` come out in the same order as `acceptance_rates` and the `draws.tsv`
/// chain blocks. Ids are the chain numbers that name `chain_N/`.
///
/// Best-effort by design: this runs after every posterior artifact is already
/// on disk, so a failure here reports itself on stderr and leaves the fit
/// intact rather than failing a completed run.
fn write_cross_chain_compat(
    out: &crate::out::Out,
    config: &FitRunConfig,
    dt: f64,
    all_results: &[(usize, Vec<PGASSweep>, Vec<f64>)],
    chain_final_draw: Vec<ChainFinalDraw>,
    files: &dyn super::output::RunWriter,
) {
    use super::cross_chain_compat::{ChainDraw, CrossChainCompat};

    // Only chains that sampled. `chain_final_draw[id]` is `None` exactly for a
    // chain refused at its start, which `all_results` has already
    // dropped — the `filter_map` keeps the two in agreement rather than
    // assuming it.
    let draws: Vec<ChainDraw<'_>> = all_results.iter()
        .filter_map(|(chain_id, _, _)| {
            chain_final_draw.get(*chain_id)?.as_ref().map(|(params, traj)| ChainDraw {
                chain: ChainIndex(*chain_id),
                params,
                trajectory: traj,
            })
        })
        .collect();
    if draws.len() < 2 {
        return;
    }

    let observations: Vec<sim::inference::particle_filter::Observation> =
        config.observations.iter()
            .map(|o| sim::inference::particle_filter::Observation {
                time: o.time, value: o.value,
            })
            .collect();
    let obs_model = config.build_obs_model();
    // The method pins `StepPolicy::Snap` (see `pgas_config` above), under which
    // `build_substep_grid`'s obs map is `build_obs_at_substep` — the same map
    // `run_pgas` scored every recorded `transition_ll` against.
    let t_start = config.compiled.model.simulation.t_start;
    let obs_at_substep = match sim::inference::pgas::build_obs_at_substep(
        &observations, t_start, dt)
    {
        Ok(m) => m,
        Err(e) => {
            out.say(format_args!("warning: cross-chain compatibility matrix skipped: {e}"));
            return;
        }
    };

    let compat = match CrossChainCompat::compute(
        &config.compiled, &draws, &observations, dt, &obs_model, &obs_at_substep)
    {
        Ok(Some(c)) => c,
        Ok(None) => return,
        Err(e) => {
            out.say(format_args!("warning: cross-chain compatibility matrix skipped: {e}"));
            return;
        }
    };
    if let Err(e) = compat.write(files) {
        out.say(format_args!("warning: {e}"));
    }
}

// ── Diagnostics ──────────────────────────────────────────────────

/// `fit_state.toml`'s `acceptance_rate`: over chain `chain`'s retained
/// sweeps, the mean fraction of parameters whose update was accepted.
///
/// On a resumed leaf the whole chain's rate is the count-weighted combination
/// of the base's rate over its retained sweeps (`prior.acceptance_rate`, the
/// count being the chain's `inherited` rows) and this call's over its own. The
/// base records the rate of its best chain only, so the combination is made
/// when that is `chain`; otherwise the rate is this call's sweeps' alone (the
/// run spec says so). `None` when `chain` did not sample in this call.
fn best_chain_acceptance(
    chain: usize,
    results: &[(usize, Vec<PGASSweep>, Vec<f64>)],
    inherited: &[Option<super::resumed_chain::InheritedDraws>],
    prior: Option<&FitState>,
) -> Option<f64> {
    let at = results.iter().position(|(c, _, _)| *c == chain)?;
    let sweeps = &results[at].1;
    let n_new = sweeps.len();
    let new_rate = sweeps.iter()
        .map(|s| s.accepted.iter().filter(|&&a| a).count() as f64 / s.accepted.len().max(1) as f64)
        .sum::<f64>() / n_new.max(1) as f64;
    let n_base = inherited[at].as_ref().map_or(0, |b| b.index.len());
    Some(match prior.filter(|p| p.best_chain.0 == chain).and_then(|p| p.acceptance_rate) {
        Some(base_rate) => count_weighted((base_rate, n_base), (new_rate, n_new)),
        None => new_rate,
    })
}

/// Two rates, each a mean over its own count of items, as the one mean over
/// all of them. `new`'s rate when there are no items at all.
fn count_weighted(base: (f64, usize), new: (f64, usize)) -> f64 {
    let n = base.1 + new.1;
    if n == 0 {
        return new.0;
    }
    (base.0 * base.1 as f64 + new.0 * new.1 as f64) / n as f64
}

/// R̂ / ESS over each chain's retained draws: a resumed chain's `inherited`
/// rows from its base (parallel to `results`, in `estimated_params` order),
/// then the sweeps this call kept.
fn compute_diagnostics(
    results: &[(usize, Vec<PGASSweep>, Vec<f64>)],
    inherited: &[Option<super::resumed_chain::InheritedDraws>],
    estimated_params: &[super::layout::EstimatedSpec],
) -> MethodConvergence {
    let chain_ids: Vec<ChainIndex> = results.iter().map(|(c, _, _)| ChainIndex(*c)).collect();
    MethodConvergence::compute(&chain_ids, estimated_params.iter().enumerate().map(|(p, spec)| {
        let chains: Vec<Vec<f64>> = results.iter().zip(inherited)
            .map(|((_, sweeps, _), base)| {
                base.iter().flat_map(|b| b.column(p))
                    .chain(sweeps.iter().map(|s| s.params[spec.index]))
                    .collect()
            })
            .collect();
        (spec.name.clone(), chains)
    }))
}

/// The `trajectories` key of `pgas_summary.json` — the per-chain saved-vs-
/// forkable block, keyed the same way `acceptance_rates` is (one entry
/// per surviving chain, in `results` order).
///
/// Written next to the producer so the reader
/// ([`read_saved_path_counts`]) cannot drift from it.
pub(crate) const TRAJECTORIES_KEY: &str = "trajectories";

/// One chain's row of the `trajectories` block.
#[derive(Debug, Clone)]
pub(crate) struct ChainSavedPaths {
    /// Which chain this row is, the number that names its `chain_N/` directory.
    /// Read from the artifact rather than inferred from the row's position:
    /// the rows are the chains that survived their start, so on a
    /// method where any chain was refused the two differ.
    pub chain: u64,
    /// Latent paths this chain wrote.
    pub n_saved: u64,
    /// Of those, the ones whose sweep is also a retained draw.
    pub n_forkable: u64,
}

/// The `trajectories` block of a method summary, read back.
#[derive(Debug, Clone)]
pub(crate) struct SavedPathReport {
    /// Retained **draws** between saved paths — not sweeps — or `None` when
    /// the method saved none.
    pub draw_stride: Option<u64>,
    /// Sweeps between retained draws.
    pub thin: u64,
    /// One row per chain, in the summary's chain order.
    pub per_chain: Vec<ChainSavedPaths>,
}

/// Read the `trajectories` block back out of a method summary JSON. `None` for
/// a summary that carries no such block — a PMMH or `mh` method saves no
/// latent paths at all — and for one whose per-chain arrays disagree in
/// length, which is not a report.
///
/// `chain_id` is required, not defaulted. A block without it cannot say which
/// chain each row is, and the row's position is not an answer: a method that
/// refused a chain at its start has survivors whose ids are not `0..n`. A
/// block without `chain_id` is therefore read as no report at all rather
/// than rendered against a positional guess.
pub(crate) fn read_saved_path_counts(
    summary: &serde_json::Value,
) -> Option<SavedPathReport> {
    let t = summary.get(TRAJECTORIES_KEY)?;
    let arr = |k: &str| -> Vec<u64> {
        t.get(k)
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
            .unwrap_or_default()
    };
    // Required, not defaulted: `?` here is the whole point. A block with no
    // `chain_id` is not a report, because nothing else in it says which chain
    // a row is.
    t.get("chain_id")?;
    let chain_id = arr("chain_id");
    let saved = arr("n_saved");
    let forkable = arr("n_forkable");
    // A short `chain_id` would otherwise be absorbed by `zip`, which stops at
    // the shorter side and would silently drop the trailing chains.
    if saved.len() != forkable.len() || chain_id.len() != saved.len() {
        return None;
    }
    Some(SavedPathReport {
        draw_stride: t.get("draw_stride").and_then(|v| v.as_u64()),
        thin: t.get("thin").and_then(|v| v.as_u64())?,
        per_chain: chain_id.into_iter().zip(saved).zip(forkable)
            .map(|((chain, n_saved), n_forkable)| {
                ChainSavedPaths { chain, n_saved, n_forkable }
            })
            .collect(),
    })
}

#[allow(clippy::too_many_arguments)]
fn write_summary(
    files: &dyn super::output::RunWriter,
    results: &[(usize, Vec<PGASSweep>, Vec<f64>)],
    kernel: sim::inference::diagnostic::AcceptanceKernel,
    thin: usize,
    traj_plan: &TrajectoryStridePlan,
    saved_paths: &SavedPathCounts,
    restarts: &[(usize, usize)],
    n_trajectories: usize,
    diagnostics: &MethodConvergence,
    withheld: Option<&score::convergence::ConvergenceError>,
    chain_logliks: Option<&super::chain_diagnostics::ChainLoglikAgreement>,
    path_renewal: Option<&super::path_renewal::PathRenewal>,
    filter_ess: Option<&super::filter_ess::FilterEss>,
    latent_convergence: Option<&super::latent_convergence::LatentConvergence>,
) -> Result<(), String> {
    let acceptance_rates: Vec<Vec<f64>> = results.iter()
        .map(|(_, _, rates)| rates.clone())
        .collect();

    let mut summary = serde_json::json!({
        // The tag a consumer keys on to know which statistics the `rhat` and
        // `ess` keys below hold. `serde_json` writes a map in key order, so
        // it lands where the sort puts it rather than first.
        "schema": crate::run_meta::FIT_SUMMARY_SCHEMA,
        "method": "pgas",
        "n_chains": results.len(),
        "acceptance_rates": acceptance_rates,
        // The chain each row of `acceptance_rates` belongs to: refused chains
        // leave no row, so a row's position is not its chain.
        "acceptance_chains": results.iter().map(|(c, _, _)| *c).collect::<Vec<usize>>(),
        "acceptance_kernel": kernel,
        // Thinning factor: `n_samples` (kept draws) × `thin` = raw sampling
        // iterations, the thinning-invariant denominator for ESS/iteration.
        "thin": thin,
        // `n_saved` is the latent paths a chain wrote; `n_forkable` is
        // how many of those landed on a retained draw and are therefore usable
        // by `simulate --init-state fit` or a `last_obs`-anchored `quantities`
        // entry. A path is only written on a retained draw, so the two agree
        // unless a chain resumed partway in or a record was skipped as
        // incoherent — both are reported rather than re-derived.
        TRAJECTORIES_KEY: {
            "n_trajectories": n_trajectories,
            "draw_stride": traj_plan.draw_stride,
            "thin": thin,
            // Which chain each row is. The rows are the chains that survived
            // their start, so a row's position is not its chain id whenever
            // one was refused — the id is recorded, never inferred.
            "chain_id": saved_paths.chain_id,
            "chain_numbering": super::cross_chain_compat::CHAIN_NUMBERING,
            "n_saved": saved_paths.n_saved,
            "n_forkable": saved_paths.n_forkable,
        },
        // Per chain that ran, the retained draws this run gave a restart state
        // in `restart_states.tsv` and those whose path was incoherent and got
        // none (a forecast from the fit's states then refuses the fit).
        super::restart_states::RESTART_STATES_KEY: {
            "chain_id": results.iter().map(|(c, _, _)| *c).collect::<Vec<usize>>(),
            "n_written": results.iter().map(|(c, _, _)| restarts[*c].0).collect::<Vec<usize>>(),
            "n_skipped": results.iter().map(|(c, _, _)| restarts[*c].1).collect::<Vec<usize>>(),
        },
    });
    // Trajectory renewal resolved in time, plus the two derived numbers and
    // the ancestor-sampling acceptance rate; `trace.tsv` carries
    // `trajectory_renewal` and `renewal_b0 … renewal_b9` per sweep. The block
    // is omitted, not nulled, for a method that retained no sweep: a row of
    // nulls would read as "measured, found nothing".
    if let Some(pr) = path_renewal {
        let block = serde_json::to_value(pr)
            .map_err(|e| format!("cannot serialize the path-renewal profile: {e}"))?;
        summary.as_object_mut().expect("json! built an object")
            .insert(super::path_renewal::PATH_RENEWAL_KEY.to_string(), block);
    }
    // The filter's ESS at every observation, pooled: the summary
    // scalars and the starved observations; the per-chain profile is
    // `filter_ess.tsv`. Omitted, not nulled, when no sweep scored anything.
    if let Some(fe) = filter_ess {
        summary.as_object_mut().expect("json! built an object")
            .insert(super::filter_ess::FILTER_ESS_KEY.to_string(), fe.summary_block());
    }
    // Latent-path convergence: the per-bin reduction and the agreement
    // horizon; the per-cell table is `latent_convergence.tsv`. Omitted, not
    // nulled, when the method could not compute it.
    if let Some(lc) = latent_convergence {
        summary.as_object_mut().expect("json! built an object")
            .insert(super::latent_convergence::LATENT_CONVERGENCE_KEY.to_string(), lc.summary_block());
    }
    // Every convergence key comes from one producer, so a statistic cannot be
    // live in this summary and silently absent from pmmh's.
    summary.as_object_mut().expect("json! built an object")
        .extend(diagnostics.summary_fields(withheld));
    super::chain_diagnostics::insert_agreement(&mut summary, chain_logliks)?;

    let name = crate::run_meta::FitAlgorithm::Pgas.summary_filename();
    let contents = serde_json::to_string_pretty(&summary)
        .map_err(|e| format!("json error: {}", e))?;
    files.put(&name, contents.as_bytes())
        .map_err(|e| format!("cannot write {name}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole chain's acceptance rate is the mean over every retained
    /// sweep: 30 base sweeps at 0.4 and 10 new at 0.8 are 40 sweeps at 0.5.
    #[test]
    fn a_resumed_rate_is_the_count_weighted_mean_of_the_two_segments() {
        assert_eq!(count_weighted((0.4, 30), (0.8, 10)), 0.5);
        assert_eq!(count_weighted((0.4, 0), (0.8, 10)), 0.8, "no base sweeps: the new rate");
        assert_eq!(count_weighted((0.4, 30), (0.8, 0)), 0.4, "no new sweeps: the base rate");
        assert_eq!(count_weighted((0.4, 0), (0.8, 0)), 0.8);
    }

    /// The `trajectories` reader's contract on chain ids. Rendering cannot
    /// test this: an empty `per_chain` and no report at all both render as
    /// nothing, so the discriminating assertions belong here.
    #[test]
    fn a_trajectories_block_without_usable_chain_ids_is_not_a_report() {
        let block = |extra: serde_json::Value| -> serde_json::Value {
            let mut t = serde_json::json!({
                "thin": 1,
                "draw_stride": 600,
                "n_saved": [10, 10],
                "n_forkable": [10, 8],
            });
            for (k, v) in extra.as_object().expect("object").iter() {
                t[k] = v.clone();
            }
            serde_json::json!({ TRAJECTORIES_KEY: t })
        };

        // Complete: the ids are read back as written, not as positions.
        let got = read_saved_path_counts(&block(serde_json::json!({"chain_id": [4, 7]})))
            .expect("a complete block is a report");
        assert_eq!(
            got.per_chain.iter().map(|c| (c.chain, c.n_saved, c.n_forkable))
                .collect::<Vec<_>>(),
            vec![(4, 10, 10), (7, 10, 8)],
            "each row keeps its own chain id and both counts"
        );

        // Absent: a method written before the ids were recorded. Reading it as
        // `1..n` would be a guess, and on a method that refused a chain at its
        // start it would be a wrong one.
        assert!(
            read_saved_path_counts(&block(serde_json::json!({}))).is_none(),
            "a block with no chain_id is not a report"
        );

        // Present but short. `zip` stops at the shorter side, so without the
        // length check this would render as a one-chain table -- a silently
        // truncated report, which is worse than none.
        assert!(
            read_saved_path_counts(&block(serde_json::json!({"chain_id": [4]}))).is_none(),
            "a chain_id array shorter than the counts is not a report"
        );
    }

    // ── gh#727: latent paths are spaced over retained draws ──────────────

    /// Count the two sweep-selection rules by REPLAYING them, sweep by sweep.
    /// The path predicate is [`writes_path`] — the very function the per-chain
    /// write site calls — so the replay cannot drift from what is written; the
    /// draw predicate is `sim/inference/pgas.rs`'s retention guard, spelled out
    /// here. Neither uses the closed-form `div_ceil` arithmetic under test.
    /// Returns `(n_saved, n_draws, n_forkable)`.
    fn replay_counts(
        n_sweeps: usize, burn_in: usize, draw_stride: Option<usize>, thin: usize,
    ) -> (usize, usize, usize) {
        let (mut saved, mut draws, mut forkable) = (0, 0, 0);
        for sweep in burn_in..n_sweeps {
            let k = sweep - burn_in;
            // `cli/src/fit/pgas.rs` write site.
            let is_saved = writes_path(k, thin, draw_stride);
            // `sim/inference/pgas.rs` retention guard.
            let is_draw = k.is_multiple_of(thin);
            saved += usize::from(is_saved);
            draws += usize::from(is_draw);
            forkable += usize::from(is_saved && is_draw);
        }
        (saved, draws, forkable)
    }

    /// The closed form must agree with a replay of both predicates over every
    /// sweep, across a grid spanning strides that do and do not divide the draw
    /// count. Without this the counts could be plausible and wrong — an earlier
    /// `div_ceil` slip was caught here.
    #[test]
    fn plan_counts_match_a_replay_of_both_predicates() {
        for &n_post_burnin in &[0usize, 1, 2, 7, 30, 97, 360, 1000] {
            for &n_trajectories in &[0usize, 1, 2, 3, 7, 11, 50, 200, 1001] {
                for &thin in &[0usize, 1, 2, 3, 5, 7, 13, 100] {
                    let burn_in = 11;
                    let n_sweeps = burn_in + n_post_burnin;
                    let plan = TrajectoryStridePlan::resolve(
                        n_sweeps, burn_in, n_trajectories, thin);
                    let (saved, draws, forkable) =
                        replay_counts(n_sweeps, burn_in, plan.draw_stride, thin);
                    assert_eq!(
                        (plan.n_saved, plan.n_draws, plan.n_forkable),
                        (saved, draws, forkable),
                        "N={n_post_burnin} n_traj={n_trajectories} thin={thin}",
                    );
                }
            }
        }
    }

    /// Every path a method writes lands on a retained draw. That is the property
    /// the change buys, so it is asserted against the replay — not read off the
    /// one field that is defined to equal the other.
    #[test]
    fn every_written_path_lands_on_a_retained_draw() {
        for &n_post_burnin in &[0usize, 1, 2, 7, 30, 97, 360, 1000] {
            for &n_trajectories in &[0usize, 1, 2, 3, 7, 11, 50, 200, 1001] {
                for &thin in &[0usize, 1, 2, 3, 5, 7, 13, 100] {
                    let burn_in = 11;
                    let n_sweeps = burn_in + n_post_burnin;
                    let plan = TrajectoryStridePlan::resolve(
                        n_sweeps, burn_in, n_trajectories, thin);
                    let (saved, _, forkable) =
                        replay_counts(n_sweeps, burn_in, plan.draw_stride, thin);
                    assert_eq!(saved, forkable,
                        "a path was written on a sweep that retains no draw \
                         (N={n_post_burnin} n_traj={n_trajectories} thin={thin})");
                    assert_eq!(plan.n_forkable, plan.n_saved,
                        "N={n_post_burnin} n_traj={n_trajectories} thin={thin}");
                }
            }
        }
    }

    /// The issue's long run, at the request that used to lose four fifths of
    /// the written paths: 36000 post-burn-in sweeps, `thin = 5`,
    /// `n_trajectories = 250`. Spacing over sweeps wrote 250 paths of which 50
    /// were usable; spacing over the 7200 retained draws writes 258 and every
    /// one of them is usable.
    #[test]
    fn the_long_runs_250_requested_paths_are_all_usable() {
        let plan = TrajectoryStridePlan::resolve(38_000, 2_000, 250, 5);
        assert_eq!(plan.n_post_burnin, 36_000);
        assert_eq!(plan.n_draws, 7_200, "thin = 5 over 36000 sweeps");
        assert_eq!(plan.draw_stride, Some(28), "7200 / 250 = 28 retained draws");
        assert_eq!(plan.n_saved, 258, "7200 / 28, rounded up");
        assert_eq!(plan.n_forkable, 258, "every written path is on a draw");
        assert!(plan.n_saved >= 250, "the request is met, not truncated");

        // The old rule for the same config, spelled out rather than cited: a
        // stride of 36000 / 250 = 144 SWEEPS, not a multiple of 5, so written
        // sweeps and retained sweeps met only every lcm(144, 5) = 720.
        let (mut old_saved, mut old_forkable) = (0usize, 0usize);
        for k in 0..36_000usize {
            let is_saved = k.is_multiple_of(144);
            old_saved += usize::from(is_saved);
            old_forkable += usize::from(is_saved && k.is_multiple_of(5));
        }
        assert_eq!((old_saved, old_forkable), (250, 50),
            "the sweep-spaced rule wrote 250 paths and left 50 usable");
        assert!(plan.n_forkable > old_forkable * 5,
            "the draw-spaced rule must not lose paths the sweep-spaced one kept");
    }

    /// The other end of the issue's non-monotone pair. Under the sweep-spaced
    /// rule `n_trajectories = 200` kept all 200 while 250 kept only 50; under
    /// the draw-spaced rule both keep everything they write.
    #[test]
    fn the_low_end_of_the_non_monotone_pair_still_loses_nothing() {
        let plan = TrajectoryStridePlan::resolve(38_000, 2_000, 200, 5);
        assert_eq!(plan.n_draws, 7_200);
        assert_eq!(plan.draw_stride, Some(36), "7200 / 200");
        assert_eq!(plan.n_saved, 200);
        assert_eq!(plan.n_forkable, 200);
    }

    /// Both counts are non-decreasing in `n_trajectories`. Under the
    /// sweep-spaced rule `n_saved` was monotone but `n_forkable` was NOT —
    /// 250 requested paths yielded 50 usable ones where 200 yielded 200 — so
    /// the usable count is asserted first and by itself, and the written count
    /// alongside it. This is the point of the change, asserted over a swept
    /// range rather than inferred from two spot values.
    #[test]
    fn saved_and_forkable_paths_are_monotone_in_n_trajectories() {
        for &(n_sweeps, burn_in) in &[(38_000usize, 2_000usize), (1_137, 11), (60, 20)] {
            for &thin in &[0usize, 1, 2, 3, 5, 7, 13] {
                let (mut prev_saved, mut prev_forkable) = (0usize, 0usize);
                for n_trajectories in 0..=800usize {
                    let plan = TrajectoryStridePlan::resolve(
                        n_sweeps, burn_in, n_trajectories, thin);
                    assert!(plan.n_forkable >= prev_forkable,
                        "raising n_trajectories to {n_trajectories} DROPPED the \
                         USABLE path count from {prev_forkable} to {} \
                         (n_sweeps={n_sweeps} burn_in={burn_in} thin={thin})",
                        plan.n_forkable);
                    assert!(plan.n_saved >= prev_saved,
                        "raising n_trajectories to {n_trajectories} DROPPED the \
                         written path count from {prev_saved} to {} \
                         (n_sweeps={n_sweeps} burn_in={burn_in} thin={thin})",
                        plan.n_saved);
                    prev_saved = plan.n_saved;
                    prev_forkable = plan.n_forkable;
                }
            }
        }
    }

    /// A request is met whenever there are that many draws to spread over, and
    /// never exceeds the draws that exist.
    #[test]
    fn a_request_is_met_when_there_are_enough_draws() {
        for &(n_draws_target, n_trajectories) in
            &[(7_200usize, 250usize), (7_200, 200), (40, 20), (40, 8), (12, 200)]
        {
            let thin = 5;
            let burn_in = 100;
            let n_sweeps = burn_in + n_draws_target * thin;
            let plan = TrajectoryStridePlan::resolve(
                n_sweeps, burn_in, n_trajectories, thin);
            assert_eq!(plan.n_draws, n_draws_target);
            assert!(plan.n_saved >= n_trajectories.min(n_draws_target),
                "asked for {n_trajectories} of {n_draws_target} draws, got {}",
                plan.n_saved);
            assert!(plan.n_saved <= n_draws_target,
                "cannot save more paths than there are draws");
        }
    }

    /// The issue's first measurement, in the new arithmetic: 9000 post-burn-in
    /// sweeps at `thin = 2` is 4500 retained draws, and 600 requested paths is
    /// one every 7 draws. The sweep-spaced rule wrote 600 and left 300 usable.
    #[test]
    fn the_reported_written_then_halved_shape_is_gone() {
        let plan = TrajectoryStridePlan::resolve(10_000, 1_000, 600, 2);
        assert_eq!(plan.n_post_burnin, 9_000);
        assert_eq!(plan.n_draws, 4_500);
        assert_eq!(plan.draw_stride, Some(7), "4500 / 600");
        assert_eq!(plan.n_saved, 643, "4500 / 7, rounded up");
        assert_eq!(plan.n_forkable, 643, "all of them, not half");
    }

    /// `n_trajectories = 0` disables path saving: nothing is written, and the
    /// write site agrees rather than slipping one path through at `burn_in`.
    #[test]
    fn saving_no_paths_at_all_writes_nothing() {
        let plan = TrajectoryStridePlan::resolve(10_000, 1_000, 0, 2);
        assert_eq!(plan.draw_stride, None);
        assert_eq!((plan.n_saved, plan.n_forkable), (0, 0));
        assert_eq!(plan.n_draws, 4_500, "draws are still retained");
        assert!(!writes_path(0, 2, None), "not even the sweep at burn_in");
        let (saved, _, _) = replay_counts(10_000, 1_000, None, 2);
        assert_eq!(saved, 0);
    }

    /// A `thin` at least as large as the post-burn-in run retains one draw, so
    /// there is one path to write and it is on that draw. The nine unusable
    /// paths the sweep-spaced rule wrote alongside it are gone.
    #[test]
    fn a_thin_larger_than_the_run_writes_one_path_on_its_one_draw() {
        // 100 post-burn-in sweeps, thin 500 → only the sweep at burn_in.
        let plan = TrajectoryStridePlan::resolve(1_100, 1_000, 10, 500);
        assert_eq!(plan.n_draws, 1);
        assert_eq!(plan.draw_stride, Some(1), "(1 / 10).max(1)");
        assert_eq!(plan.n_saved, 1, "one draw, so one path — not 10");
        assert_eq!(plan.n_forkable, 1);
    }

    /// `thin = 0` is not rejected upstream, and `is_multiple_of(0)` retains
    /// only the sweep at `burn_in`. The arithmetic must model that rather than
    /// divide by zero, at the write site as well as in the closed form.
    #[test]
    fn a_zero_thin_retains_one_draw_and_does_not_panic() {
        let plan = TrajectoryStridePlan::resolve(1_100, 1_000, 10, 0);
        assert_eq!(plan.n_draws, 1);
        assert_eq!(plan.n_saved, 1);
        assert_eq!(plan.n_forkable, 1);
        assert!(writes_path(0, 0, Some(1)), "the sweep at burn_in is draw 0");
        assert!(!writes_path(1, 0, Some(1)), "nothing else is a draw");
        let (saved, draws, forkable) =
            replay_counts(1_100, 1_000, plan.draw_stride, 0);
        assert_eq!((plan.n_saved, plan.n_draws, plan.n_forkable),
            (saved, draws, forkable), "must match the predicates at thin = 0");
    }

    /// A burn-in covering the whole run retains no draw and writes no path.
    #[test]
    fn a_burn_in_covering_the_whole_run_saves_nothing() {
        let plan = TrajectoryStridePlan::resolve(1_000, 1_000, 10, 5);
        assert_eq!(plan.n_post_burnin, 0);
        assert_eq!(plan.n_draws, 0);
        assert_eq!(plan.draw_stride, None);
        assert_eq!((plan.n_saved, plan.n_forkable), (0, 0));
    }
    /// The summary's counts come from the sweeps each chain ACTUALLY wrote,
    /// intersected with the draws it actually retained — not from the stride
    /// re-derived. A chain whose record was incoherent on some sweep writes
    /// fewer paths, and the artifact must say so.
    #[test]
    fn measured_saved_paths_intersect_the_retained_draws_per_chain() {
        // thin = 2 from burn_in = 100: retained draws at 100, 102, … 110.
        let retained_sweeps: Vec<usize> = (0..6).map(|i| 100 + 2 * i).collect();
        let retained = vec![
            (0usize, retained_sweeps.clone()),
            (1usize, retained_sweeps.clone()),
        ];
        // Chain 0: stride 5 → 100, 105, 110; only 100 and 110 are even offsets.
        // Chain 1: the same stride, but the path at 105 was skipped as
        // incoherent, so only two were written and both are forkable.
        let saved_sweeps = vec![vec![100, 105, 110], vec![100, 110]];
        let counts = SavedPathCounts::measure(&retained, &saved_sweeps);
        assert_eq!(counts.n_saved, vec![3, 2]);
        assert_eq!(counts.n_forkable, vec![2, 2]);
    }

    /// gh#823: the `chain_id` the summary records is the CHAIN — the number
    /// that names its `chain_N/` directory — never the row's position in the
    /// block.
    ///
    /// `retained` holds only the chains that survived their start (gh#607), so
    /// on a method where any chain was refused the two differ. Here chains 0 and
    /// 2 of 4 refused, leaving chains 1 and 3: the block must say `[1, 3]`. A
    /// positional emitter says `[0, 1]` and sends a reader inspecting "chain 0"
    /// to a directory holding only `trace.tsv`.
    ///
    /// `chain_starts.tsv` numbers its own `chain_id` column the same way and
    /// says so in its header, so the two artifacts name a chain identically
    /// (gh#781). This test pins THIS one.
    #[test]
    fn the_recorded_chain_id_is_the_surviving_chain() {
        // Chains 0 and 2 were refused, so `retained` — which the caller
        // builds from `all_results`, the survivors in chain order — holds
        // chains 1 and 3.
        let retained = vec![(1usize, vec![10, 12]), (3usize, vec![10, 12])];
        // Indexed by chain over ALL chains, refused ones included:
        // the refused chains' slots are empty because they never ran.
        let saved_sweeps = vec![vec![], vec![10, 12], vec![], vec![10]];
        let counts = SavedPathCounts::measure(&retained, &saved_sweeps);
        assert_eq!(
            counts.chain_id,
            vec![ChainIndex(1), ChainIndex(3)],
            "the surviving chains' own ids, matching chain_1/ and chain_3/"
        );
        // And the counts are read from each survivor's OWN slot, not from the
        // row's position — chain 3 wrote one path, chain 1 wrote two. A
        // positional lookup would report chain 1's counts against chain 3.
        assert_eq!(counts.n_saved, vec![2, 1]);
        assert_eq!(counts.n_forkable, vec![2, 1]);
    }
}
