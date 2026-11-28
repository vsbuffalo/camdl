//! The simulation engine over a [`SimulateJob`] (`docs/camdl-run-spec.md`
//! §3.1): it expands the job into cells, derives each cell's seeds and builds
//! each cell's [`SimRun`] ([`plan_grid`]), and [`run_job`] simulates the
//! cells and hands each to a [`RunSink`].
//!
//! `camdl simulate` plans its grid with [`plan_grid`] and runs each cell
//! under its store claim in `crate::sim_command`. `camdl predict`'s
//! free-forward replay calls [`run_job`] with its own sink.
//!
//! ## Seeds and determinism
//!
//! Paired scenarios stay coupled only while the RNG is consumed in the same
//! order on both sides (`.claude/rules/sim-and-inference.md`, "RNG and
//! paired-seed coupling"); a change to this arithmetic changes every
//! simulation's random stream. [`process_seed_for`] computes:
//!
//! ```text
//! process_seed = if explicit --seeds { seeds[rep] }
//!                else if single run  { base_seed }
//!                else { base_seed ^ (point_idx * SEED_MIX_DRAW)
//!                                 ^ (rep       * SEED_MIX_REP) }
//! obs_seed     = process_seed ^ SEED_MIX_OBS
//! // the scenario is absent from the seed mix: scenarios share random numbers.
//! ```
//!
//! For a sweep the `point_idx` that enters the mix is 0 (see [`plan_grid`]).
//! A cell's `process_seed` depends only on `(explicit_seeds, base_seed,
//! point_idx, rep, total_runs)`, never on the scenario or on the order cells
//! run in, so a parallel grid and a sequential one produce identical per-cell
//! trajectories. The grid is built first; cells run in `scenario → point →
//! rep` index order (sequential) or under Rayon (parallel), and the sink
//! merges results in that canonical order. `tests/determinism_pin.rs` pins
//! the seed derivation and determinism.

use std::collections::HashMap;

use indexmap::IndexMap;
use rayon::prelude::*;

use crate::sim_job::{ScenarioRef, SimulateJob};
use crate::util::{self, SimRun, SEED_MIX_OBS};

/// The process seed of one cell.
///
/// * `explicit_seeds` — `Some(&[..])` when `--seeds` listed seeds
///   explicitly. Then the `rep` index selects directly.
/// * `total_runs == 1` — a lone run uses `base_seed` untouched.
/// * otherwise — XOR-mix `point_idx` and `rep` into `base_seed`.
///
/// The scenario index is not an input, so paired scenarios (`--enable`, for
/// example) share the baseline's random stream byte for byte until the
/// intervention fires (common random numbers).
pub fn process_seed_for(
    explicit_seeds: Option<&[u64]>,
    base_seed: u64,
    point_idx: usize,
    rep: usize,
    total_runs: usize,
) -> u64 {
    if let Some(seeds) = explicit_seeds {
        seeds[rep]
    } else if total_runs == 1 {
        base_seed
    } else {
        util::mix_cell_seed(base_seed, point_idx as u64, rep as u64)
    }
}

/// The fully-resolved spec for one cell, computed before simulation so the
/// grid can be planned (and parallelised) up front. Cheap to clone.
#[derive(Clone)]
pub struct CellSpec {
    /// 0-based global run index in canonical order (`scenario → point →
    /// rep`). Drives the combined tables' `replicate` column.
    pub run_idx: usize,
    /// 0-based position on the parameter-point axis (the draw row or the
    /// design point): the engine's index — a draw's seed index, its origin-
    /// state row, the quantities group key.
    pub point_idx: usize,
    /// The id the cell is written under in the combined tables, the
    /// observation tables and the ensemble record: a sweep file's own
    /// `point_id` for the row, else `point_idx`
    /// ([`crate::sim_job::ParamSource::point_id`]).
    pub point_id: usize,
    /// The scenario reference for this cell.
    pub scenario: ScenarioRef,
    /// The param-point override map for this cell (sweep point / draw row).
    pub point_overrides: IndexMap<String, f64>,
    /// The process seed (drives the trajectory RNG).
    pub process_seed: u64,
    /// The observation seed (`process_seed ^ SEED_MIX_OBS`).
    pub obs_seed: u64,
    /// The `SimRun` that produces this cell.
    pub sim_run: SimRun,
}

/// A completed cell: its spec, the simulated trajectory, and the resolved
/// cell it ran ([`crate::sim_config::ResolvedCell`]) — the one value a store
/// sink builds the written leaf's identity from. Handed to
/// [`RunSink::merge_cell`] in canonical order.
pub struct CellResult {
    pub spec: CellSpec,
    pub traj: sim::Trajectory,
    pub cell: crate::sim_config::ResolvedCell,
}

impl CellResult {
    /// The model the cell ran: scenario, horizon and parameter values applied.
    pub fn model(&self) -> &ir::Model {
        &self.cell.run.model
    }
}

/// The grid shape, computed once up front so a sink can size headers /
/// print a banner before any cell runs.
pub struct Grid {
    pub total_runs: usize,
    /// Rayon thread count requested by the job (1 = sequential).
    pub parallel: usize,
}

/// Output strategy for [`run_job`].
///
/// The engine plans the grid, runs every cell (sequentially or via Rayon),
/// then calls [`RunSink::merge_cell`] for each in canonical
/// `scenario → point → rep` order. A sink that writes per-cell output does
/// its work in `merge_cell`; one that builds combined output can accumulate
/// there and flush in `on_finish`.
pub trait RunSink {
    /// Called once before any cell runs.
    fn on_start(&mut self, _grid: &Grid) {}
    /// Whether a planned cell should be simulated. Default `true`. A sink
    /// that already holds a cell's result can return `false`, and the engine
    /// skips its simulation and calls `on_skip`. Called in canonical order,
    /// before the simulation phase, after every seed is fixed, so skipping a
    /// cell changes no other cell's seed.
    fn should_run(&mut self, _spec: &CellSpec) -> bool {
        true
    }
    /// Called for a cell whose `should_run` returned `false`. Default
    /// no-op. Called in canonical order.
    fn on_skip(&mut self, _spec: &CellSpec) {}
    /// Called for each completed cell, in canonical order. Returns an error
    /// to abort the job.
    fn merge_cell(&mut self, cell: &CellResult) -> Result<(), String>;
    /// Called once after all cells merged (success path).
    fn on_finish(&mut self, _grid: &Grid) -> Result<(), String> {
        Ok(())
    }
}

/// Plan the cell grid for `job`: the full ordered list of [`CellSpec`]s,
/// plus the [`Grid`] shape. Pure; it simulates nothing. Iteration order is
/// `scenario → point → rep`.
pub fn plan_grid(job: &SimulateJob) -> (Vec<CellSpec>, Grid) {
    let param_points = job.source.param_points();
    let replicates = effective_replicates(job);
    let explicit_seeds = job.seeds.explicit();
    let base_seed = job.seeds.base();
    let scenarios = effective_scenarios(job);

    let total_runs = scenarios.len() * param_points.len() * replicates;
    let grid = Grid {
        total_runs,
        parallel: job.parallel.max(1),
    };

    let table_files: HashMap<String, String> =
        job.table_files.iter().cloned().collect();

    // A design coordinate does not enter the process seed. A sweep point is a
    // value the user chose, not a sample, so every design point at a given
    // replicate shares one random stream: paired differences across points
    // have low variance, and inserting a point leaves the others'
    // trajectories unchanged. A draw row
    // is a sample and keeps its index in the mix. `CellSpec.point_idx` keeps
    // the design index either way, for labelling.
    let seed_point_idx = |point_idx: usize| match job.source {
        crate::sim_job::ParamSource::Sweep { .. } => 0,
        _ => point_idx,
    };

    let mut specs = Vec::with_capacity(total_runs);
    let mut run_idx = 0usize;
    for scenario in scenarios.iter() {
        for (point_idx, point_overrides) in param_points.iter().enumerate() {
            for rep in 0..replicates {
                let process_seed = process_seed_for(
                    explicit_seeds, base_seed, seed_point_idx(point_idx), rep, total_runs,
                );
                let obs_seed = process_seed ^ SEED_MIX_OBS;
                let sim_run = build_cell_sim_run(
                    job, scenario, point_overrides, &table_files, process_seed,
                    point_idx, rep,
                );
                specs.push(CellSpec {
                    run_idx,
                    point_idx,
                    point_id: job.source.point_id(point_idx),
                    scenario: scenario.clone(),
                    point_overrides: point_overrides.clone(),
                    process_seed,
                    obs_seed,
                    sim_run,
                });
                run_idx += 1;
            }
        }
    }
    (specs, grid)
}

/// Drive the full `scenario × param-point × replicate` grid for `job`,
/// merging each completed cell into `sink` in canonical order.
///
/// When `job.parallel > 1` the simulation phase runs cells via Rayon; the
/// merge phase is always in-order. Per-cell seeds are order-independent
/// (see [`process_seed_for`]), so parallelism never perturbs trajectories.
pub fn run_job(job: &SimulateJob, sink: &mut dyn RunSink) -> Result<(), String> {
    check_scenario_coordinate_collision(job)?;
    let (specs, grid) = plan_grid(job);
    util::emit_run_notices(&crate::out::detached(), &specs.iter().map(|s| &s.sim_run).collect::<Vec<_>>());
    sink.on_start(&grid);

    // Cache classification, in canonical order and before any simulation.
    // Seeds were fixed by `plan_grid`, so skipping a cache hit moves no other
    // cell's seed.
    let to_run: Vec<CellSpec> = specs
        .into_iter()
        .filter(|spec| {
            if sink.should_run(spec) {
                true
            } else {
                sink.on_skip(spec);
                false
            }
        })
        .collect();

    // Simulation phase. Each cell is independent; run sequentially or via
    // Rayon. Results carry their spec so the merge can stay ordered.
    //
    // A lone run (one scenario × one parameter point × one replicate) shows a
    // per-timestep `t/t_end` and ETA progress bar, since a long simulation
    // otherwise prints nothing until it ends. The bar is driven by an RNG-free
    // tick threaded into the backend loop (`util::simulate_compiled`); the
    // multi-cell path passes no bar and produces the same trajectories. Any
    // per-cell progress in an ensemble belongs to the sink.
    let results: Vec<Result<CellResult, String>> = if grid.total_runs == 1 && to_run.len() == 1 {
        let spec = to_run.into_iter().next().expect("len checked == 1");
        vec![run_one_cell_with_progress(spec)]
    } else if grid.parallel > 1 {
        to_run
            .into_par_iter()
            .map(run_one_cell)
            .collect()
    } else {
        to_run.into_iter().map(run_one_cell).collect()
    };

    // Merge phase, in canonical order.
    for r in results {
        let cell = r?;
        sink.merge_cell(&cell)?;
    }

    sink.on_finish(&grid)
}

/// Run a single planned cell to a [`CellResult`].
fn run_one_cell(spec: CellSpec) -> Result<CellResult, String> {
    let (traj, cell) = util::run_cell(&spec.sim_run, None)?;
    Ok(CellResult { spec, traj, cell })
}

/// Run a lone cell with a per-timestep `t/t_end` + ETA progress bar on stderr.
///
/// Follows the `--progress` mode (`crate::out::progress`):
///   - Pretty (a terminal): a live steady-tick bar
///     `simulate · <backend>  ████░░ ETA 11s`, positioned by an RNG-free tick
///     (so the trajectory is byte-identical to the bar-less path), cleared on
///     completion.
///   - Plain (not a terminal): the bar's draw target is hidden, and a single
///     status line is printed instead, so a log shows the run started
///     without carriage returns.
///   - None: calls `run_one_cell`, with no bar and no line.
fn run_one_cell_with_progress(spec: CellSpec) -> Result<CellResult, String> {
    use crate::args::types::ForwardBackend;

    if crate::out::progress::is_none() {
        return run_one_cell(spec);
    }

    // Resolve and compile the model before the simulate bar exists. The
    // compile step (`camdlc`, through `util::load_run_model`) shows its own
    // spinner; if the simulate bar were already ticking, the two indicatif
    // draw targets would overwrite each other on stderr and leave an orphaned
    // spinner line on screen. Here the compile spinner finishes and clears
    // before the simulate bar starts. This is the resolution and compile
    // `run_one_cell` makes through `util::run_cell`, so the model is compiled
    // once.
    let cell = crate::sim_config::ResolvedCell::resolve(util::load_run_model(&spec.sim_run)?, &spec.sim_run)?;
    let compiled = cell.compile()?;

    let backend = match cell.simulator.backend() {
        ForwardBackend::Gillespie => "gillespie",
        ForwardBackend::ChainBinomial => "chain_binomial",
        ForwardBackend::Ode => "ode",
    };

    // Length 1000 matches the tick's `frac * 1000` scale in
    // `util::simulate_compiled`. Hidden in plain/none modes.
    let pb = indicatif::ProgressBar::with_draw_target(
        Some(1000),
        crate::out::progress::draw_target(),
    );
    // indicatif's `{bar}` element already renders a trailing percentage, so
    // the template has no `{percent}`, which would print it twice
    // ("61%  61%").
    pb.set_style(
        indicatif::ProgressStyle::with_template(
            "simulate \u{b7} {prefix}  {bar:24.cyan/blue} ETA {eta}",
        )
        .unwrap_or_else(|_| indicatif::ProgressStyle::default_bar())
        .progress_chars("\u{2588}\u{2591} "),
    );
    pb.set_prefix(backend.to_string());
    // Steady-tick redraw (separate render thread; never touches the sim) so
    // the bar appears and the ETA updates smoothly between `set_position`
    // calls. A no-op against a hidden draw target (plain/none).
    pb.enable_steady_tick(std::time::Duration::from_millis(100));

    if crate::out::progress::is_plain() {
        // One up-front line; the live bar is invisible off-TTY (hidden target).
        crate::out::live().progress(&format!("simulate \u{b7} {backend}: running \u{2026}"));
    }

    let result = util::simulate_compiled(&compiled, &cell, Some(&pb))
        .map(|traj| CellResult { spec, traj, cell });

    pb.finish_and_clear();
    result
}
/// Effective replicate count. With explicit seeds, replicate count tracks
/// the seed-list length (each seed is one seed-slot); otherwise it is the
/// `ParamSource`'s replicate count (Draws) or 1.
fn effective_replicates(job: &SimulateJob) -> usize {
    match job.seeds.explicit() {
        Some(seeds) => seeds.len(),
        None => job.source.replicates(),
    }
}

/// The scenario list, with the empty case expanded to the single implicit
/// arm: an empty inline patch labelled [`crate::sim_job::IMPLICIT_ARM_LABEL`],
/// which resolves through the ad-hoc path with no scenario applied.
pub(crate) fn effective_scenarios(job: &SimulateJob) -> Vec<ScenarioRef> {
    if job.scenarios.is_empty() {
        vec![ScenarioRef::Inline {
            name: crate::sim_job::IMPLICIT_ARM_LABEL.to_string(),
            enable: Vec::new(),
            disable: Vec::new(),
            params: IndexMap::new(),
        }]
    } else {
        job.scenarios.clone()
    }
}

/// Refuse a job whose scenario touches a parameter that a user-authored
/// coordinate varies — a `[sweep]` / design point set (`ParamSource::Sweep`)
/// or a `--draws <file.tsv>`, before any cell runs.
///
/// Precedence would let the scenario win: its `set` overrides, and its
/// `scale` rescales, the swept or file value in every cell. That order is
/// right for *distinct* parameters and for generated draws; on a parameter
/// the user listed values for, it would silently discard them (a sweep that
/// does not vary, a draws column with no effect). So a same-parameter overlap
/// is refused, `set` and `scale` alike. Generated draws
/// (`--draws posterior|prior|uniform`, `explicit_file: None`) are not checked:
/// a scenario over generated draws is the counterfactual those runs exist for.
///
/// The same guard refuses a `--param` (`job.cli_overrides`) or a
/// `--param-vec` row (`job.set_vec_entries`), both tier 5, on a parameter a
/// selected scenario sets or scales
/// ([`crate::params_resolver::scenario_param_flag_collision`]): the
/// value would override the scenario in every cell, so differently labelled
/// arms would run the same value. `simulate` is the only command that fills
/// either, so the flags are named as `simulate` spells them.
///
/// Called by [`run_job`], and by `simulate` once its job is built and before
/// any branch (`--dry-run`, `--event-log`), so every path refuses the same
/// grid. `simulate` does not run through [`run_job`].
pub fn check_scenario_coordinate_collision(job: &SimulateJob) -> Result<(), String> {
    use crate::params_resolver::{
        coordinate_values, scenario_coordinate_collision, scenario_param_flag_collision,
        TierFiveFlag, UserCoordinate,
    };
    use crate::sim_job::ParamSource;
    if (!job.cli_overrides.is_empty() || !job.set_vec_entries.is_empty())
        && !job.scenarios.is_empty()
    {
        let (model, _) = crate::util::load_ir(&job.model)?;
        let mut refusals: Vec<String> = Vec::new();
        refusals.extend(scenario_param_flag_collision(
            &model, &job.scenarios, TierFiveFlag::Param, &job.cli_overrides,
        )?);
        // `--param-vec PREFIX=FILE` shares `--param`'s tier; checked one file
        // at a time so the diagnostic names the file and row. Read with the
        // engine's own reader, so an unreadable file fails here as it would at
        // resolution.
        for (prefix, file) in &job.set_vec_entries {
            let rows: Vec<(String, f64)> = crate::util::load_keyed_tsv(file)
                .map_err(|e| format!("--param-vec {prefix}: {e}"))?
                .into_iter()
                .map(|(key, v)| (crate::util::param_vec_name(prefix, &key), v))
                .collect();
            refusals.extend(scenario_param_flag_collision(
                &model, &job.scenarios, TierFiveFlag::ParamVec { prefix, file }, &rows,
            )?);
        }
        if !refusals.is_empty() {
            return Err(refusals.join("\n\nerror: "));
        }
    }
    let (coordinate, varied) = match &job.source {
        ParamSource::Sweep { points, .. } => (
            UserCoordinate::Sweep,
            coordinate_values(
                points.iter().flat_map(|p| p.overrides.iter().map(|(k, v)| (k.as_str(), *v))),
            ),
        ),
        ParamSource::Draws { rows, explicit_file: Some(path), .. } => (
            UserCoordinate::DrawsFile(path),
            coordinate_values(rows.iter().flat_map(|p| p.iter().map(|(k, v)| (k.as_str(), *v)))),
        ),
        ParamSource::Draws { explicit_file: None, .. } | ParamSource::Point { .. } => {
            return Ok(());
        }
    };
    if varied.is_empty() {
        return Ok(());
    }
    // Loaded once, now that there is a coordinate to check against.
    let (model, _) = crate::util::load_ir(&job.model)?;
    let mut refusals: Vec<String> = Vec::new();
    for scenario in &effective_scenarios(job) {
        if let Some(msg) = scenario_coordinate_collision(&model, scenario, coordinate, &varied)? {
            refusals.push(msg);
        }
    }
    if refusals.is_empty() { Ok(()) } else { Err(refusals.join("\n\nerror: ")) }
}

/// The [`SimRun`] of one cell, with each parameter input routed to the tier
/// it belongs to (`docs/camdl-run-spec.md` §1.3, last wins): `--param`
/// overrides go to `overrides` (the resolver's `fixed_cli`, tier 5); a draw
/// row or sweep point goes to `point_overrides` (the draw/sweep tier, below
/// the scenario), so a scenario's `set` or `scale` wins over a draw or sweep
/// value and `--param` wins over both.
///
/// A named scenario (`scenario_name = Some`) is applied by the resolver at
/// tier 4: the preset's enable/disable/set/scale/compose. An inline scenario
/// (`scenario_name = None`) passes its enable and disable lists as
/// `adhoc_enable` / `adhoc_disable` and its `set` as `scenario_inline_set`,
/// which resolves at the same scenario tier as a preset.
pub fn build_cell_sim_run(
    job: &SimulateJob,
    scenario: &ScenarioRef,
    point_overrides: &IndexMap<String, f64>,
    table_files: &HashMap<String, String>,
    process_seed: u64,
    point_idx: usize,
    rep: usize,
) -> SimRun {
    // Draw row or sweep point: the draw/sweep tier, below the scenario.
    let point_overrides_map: HashMap<String, f64> =
        point_overrides.iter().map(|(k, v)| (k.clone(), *v)).collect();

    // `--param` overrides: the highest tier (`fixed_cli`).
    let overrides: HashMap<String, f64> =
        job.cli_overrides.iter().cloned().collect();

    let (scenario_name, adhoc_enable, adhoc_disable,
         scenario_inline_name, scenario_inline_set) = match scenario {
        // Named preset: params_resolver applies the preset's
        // enable/disable/set/scale/compose at the scenario tier (tier 4).
        ScenarioRef::Named(name) => {
            (Some(name.clone()), Vec::new(), Vec::new(), None, Vec::new())
        }
        // Inline patch, no preset: the inline enable/disable drive the
        // intervention filter, and the inline `set` resolves at the same
        // scenario tier as a preset (above the draw/sweep tier, below
        // `--param`). It is kept out of `overrides` (`fixed_cli`), so an
        // inline scenario resolves as the equivalent named preset does
        // (spec §1.3). Inline scenarios carry `set` only, never `scale`.
        ScenarioRef::Inline { name, enable, disable, params } => (
            None,
            enable.clone(),
            disable.clone(),
            Some(name.clone()),
            params.iter().map(|(k, v)| (k.clone(), *v)).collect::<Vec<_>>(),
        ),
    };

    // Which grid axis picks this cell's origin state (`InitStateRowAxis`):
    // a state file is one θ's swarm, so replicate `rep` restores row `rep`;
    // a fit's paired ensemble is one state per posterior draw, so draw
    // `point_idx` restores row `point_idx`, its own state under its own θ.
    // `run_simulate` refuses a job whose index can run past the ensemble.
    // For a caller that skips that check, `get` makes an out-of-range row a
    // cell with no restored state rather than a panic.
    let init_state = job.init_state.as_ref().and_then(|src| {
        let row = match src.axis {
            crate::sim_job::InitStateRowAxis::Replicate => rep,
            crate::sim_job::InitStateRowAxis::Draw => point_idx,
        };
        src.states.get(row).map(|state| crate::util::CellInitState {
            origin_t: src.origin_t,
            state: state.clone(),
            row: row as u64,
            ensemble_digest: src.ensemble_digest,
        })
    });

    SimRun {
        ir_path: job.model.clone(),
        params_files: job.params_files.clone(),
        overrides,
        overrides_label: None,
        point_overrides: point_overrides_map,
        fit_fixed: job.fit_fixed.clone(),
        set_vec_entries: job.set_vec_entries.clone(),
        table_files: table_files.clone(),
        scenario_name,
        t_end_override: job.t_end_override,
        t_start_override: job.t_start_override,
        // Copied verbatim onto every cell: the emission grid is one grid for
        // the whole job, like the observed window below.
        required_output_times: job.required_output_times.clone(),
        init_state,
        // Copied verbatim onto every cell, so a sweep or draw grid resolves
        // one observed window, not one per cell.
        obs_anchors: job.obs_anchors,
        adhoc_enable,
        adhoc_disable,
        scenario_inline_name,
        scenario_inline_set,
        scenario_inline_scale: Vec::new(),
        fit_base: job.fit_base.clone(),
        simulator: job.simulator.clone(),
        seed: process_seed,
        eval: job.eval,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pins the seed arithmetic without spawning the binary;
    /// `tests/determinism_pin.rs` pins it through the command line.
    #[test]
    fn process_seed_explicit_indexes_directly() {
        let seeds = [7u64, 8, 9];
        assert_eq!(process_seed_for(Some(&seeds), 0, 0, 0, 3), 7);
        assert_eq!(process_seed_for(Some(&seeds), 0, 0, 1, 3), 8);
        assert_eq!(process_seed_for(Some(&seeds), 0, 0, 2, 3), 9);
    }

    #[test]
    fn process_seed_single_run_is_base() {
        assert_eq!(process_seed_for(None, 42, 0, 0, 1), 42);
    }

    #[test]
    fn process_seed_multi_run_xor_mixes() {
        let base = 42u64;
        let s00 = process_seed_for(None, base, 0, 0, 6);
        let s01 = process_seed_for(None, base, 0, 1, 6);
        let s10 = process_seed_for(None, base, 1, 0, 6);
        // The multi-run branch must route through the canonical mix.
        assert_eq!(s00, base); // point 0 rep 0 ⇒ base ^ 0 ^ 0
        assert_eq!(s01, util::mix_cell_seed(base, 0, 1));
        assert_eq!(s10, util::mix_cell_seed(base, 1, 0));
        assert_ne!(s01, s10);
    }
}
