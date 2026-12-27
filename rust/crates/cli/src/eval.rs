//! `camdl eval` — evaluate forcings, parameters, `let` bindings and series
//! quantities on a time grid without simulation.
//!
//! Evaluates each name at each time of a grid, with every compartment at
//! zero. No RNG, no trajectories. A `let` is evaluated from the model's
//! `lets` (each let lowered on its own by the compiler, every nested let
//! inlined) when what it reads is a function of `t`, parameters, forcings,
//! tables and constants alone ([`ir::expr::run_state_read`]); one that reads
//! a compartment, `dt` or an observation's data is refused, since only a
//! running simulation supplies those. A `--define 'NAME = EXPR'` is compiled
//! by camdlc into one more entry of `lets` and evaluated as a let is.

use sim::{
    compiled_model::CompiledModel,
    propensity::{eval_expr, EvalCtx},
    state::{IntState, RealState},
};
use ir::expr::{run_state_read, Expr, RunStateRead};
use ir::model::LetLowering;
use ir::quantity::{Quantity, QuantityBody, QuantitySource};

/// What a run-state read is, in a refusal.
fn describe_run_state_read(r: &RunStateRead) -> String {
    match r {
        RunStateRead::Compartment(c) => format!("compartment '{c}'"),
        RunStateRead::StepSize => "`dt`, the integrator's step".into(),
        RunStateRead::Projected => "`projected`, an observation projection's output".into(),
        RunStateRead::ObservedColumn(c) => format!("the observation data column '{c}'"),
        RunStateRead::ObservedFlow(f) => format!("the observation flow binding '{f}'"),
        RunStateRead::ObservationAnchor => "an observation anchor, which a run's data sets".into(),
        RunStateRead::UnknownBinding(b) => format!("the binding '{b}', which the model does not hold"),
    }
}

/// The refusal of `name`, which reads `r`.
fn reads_run_state(name: &str, r: &RunStateRead) -> String {
    format!(
        "'{name}' reads {}, which only a running simulation supplies.\n  \
         Run 'camdl simulate <model> -o traj.tsv' for compartment and flow_* columns, \
         or declare the curve in `quantities {{ }}` and read it with \
         'camdl simulate --quantities-out'.",
        describe_run_state_read(r)
    )
}

/// The columns `camdl eval` writes for `name`, each a header and the expression
/// evaluated under it: one for a forcing, a parameter or a `let`, and one per
/// stratum cell of a series quantity.
///
/// Refused, with a message naming what to do instead: a `let` or a quantity
/// that reads run state, a shaped let, an indexed let that reads its use
/// site's index, a let that does not resolve on its own, a quantity that is
/// not a series of state, a compartment, a table, and an unknown name.
fn resolve_named_columns(model: &ir::Model, compiled: &CompiledModel, name: &str) -> Result<Vec<(String, Expr)>, String> {
    let one = |e: Expr| Ok(vec![(name.to_string(), e)]);
    if compiled.time_func_index.contains_key(name) {
        return one(Expr::TimeFunc(ir::expr::TimeFuncWrap {
            time_func: ir::expr::TimeFuncRef { name: name.into() },
        }));
    }

    if compiled.param_index.contains_key(name) {
        return one(Expr::Param(ir::expr::ParamExpr { param: name.into() }));
    }

    if let Some(l) = model.lets.iter().find(|l| l.name == name) {
        return match &l.lowering {
            LetLowering::Lowered { expr } => {
                match run_state_read(expr, &model.bindings, &model.per_eval_bindings) {
                    None => one(expr.clone()),
                    Some(r) => Err(reads_run_state(name, &r)),
                }
            }
            LetLowering::Shaped { dims } => Err(format!(
                "'{name}' is a shaped `let`, a table of values over {}, not a curve over time.",
                dims.join(" × ")
            )),
            LetLowering::DependsOnUseSite { index } => Err(format!(
                "'{name}' is an indexed `let` whose body reads the index '{index}', which only \
                 a transition that binds '{index}' supplies, so it has no value on its own."
            )),
            LetLowering::Unlowerable { message } => {
                Err(format!("'{name}' is a `let` that does not resolve on its own: {message}"))
            }
        };
    }

    let leaves: Vec<&Quantity> = model.quantities.iter().filter(|q| q.name == name).collect();
    if !leaves.is_empty() {
        return leaves.into_iter().map(|q| series_column(model, q)).collect();
    }

    if compiled.comp_index.contains_key(name) {
        return Err(reads_run_state(name, &RunStateRead::Compartment(name.into())));
    }

    if compiled.table_index.contains_key(name) {
        return Err(format!(
            "'{}' is a table, not a scalar expression. Tables require index arguments.", name
        ));
    }

    let cell_prefix = format!("{name}_");
    let cells: Vec<&str> = model.lets.iter()
        .map(|l| l.name.as_str())
        .filter(|n| n.starts_with(&cell_prefix))
        .collect();
    if !cells.is_empty() {
        return Err(format!(
            "unknown expression '{name}'. An indexed `let` is evaluated one cell at a time, \
             by the cell's name: {}",
            cells.join(", ")
        ));
    }

    Err(format!(
        "unknown expression '{}'. `camdl eval` evaluates a forcing function, a parameter or a \
         `let` or a series quantity by name (not a call such as `f(t)`). Available forcing \
         functions: {:?}, parameters: {:?}, lets: {:?}",
        name,
        model.time_functions.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
        model.parameters.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
        model.lets.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(),
    ))
}

/// The column of one quantity leaf: its header (the quantity's name, with its
/// stratum's levels in brackets for a stratified leaf, as an indexed
/// reference is written) and its state expression, when the leaf is a series
/// of state that reads nothing a simulation supplies.
fn series_column(model: &ir::Model, q: &Quantity) -> Result<(String, Expr), String> {
    let header = if q.stratum.is_empty() {
        q.name.clone()
    } else {
        let levels: Vec<&str> = q.stratum.iter().map(|k| k.level.as_str()).collect();
        format!("{}[{}]", q.name, levels.join(", "))
    };
    let simulate = "Run 'camdl simulate --quantities-out' to read it over a simulation.";
    match &q.body {
        QuantityBody::Reduced { source: QuantitySource::State(e), reduce: None } => {
            match run_state_read(e, &model.bindings, &model.per_eval_bindings) {
                None => Ok((header, e.clone())),
                Some(r) => Err(reads_run_state(&header, &r)),
            }
        }
        QuantityBody::Reduced { reduce: Some(_), .. } => Err(format!(
            "'{header}' is a scalar quantity, a reduction over a simulation's output times, \
             not a curve over time. {simulate}"
        )),
        QuantityBody::Reduced { source: QuantitySource::Observation { stream }, reduce: None } => Err(format!(
            "'{header}' is the simulated observation stream '{stream}', which only a \
             simulation draws. {simulate}"
        )),
        QuantityBody::Derived(_) => Err(format!(
            "'{header}' is arithmetic over scalar quantities, not a curve over time. {simulate}"
        )),
    }
}

pub fn cmd_eval(a: &crate::args::EvalArgs, compile: crate::util::CompileSettings) {
    // The forcing-extrapolation policy this command's evaluations run under,
    // installed for the rest of the command.
    let forcing =
        crate::forcing_extrapolation::ForcingPolicy::new(a.forcing_extrapolation.allow_forcing_extrapolation);
    let _forcing_route = forcing.install();
    // eval has no `--no-color`: its painters follow the environment and
    // whether each stream is a terminal.
    let out = crate::out::Out::new(false);
    let ir_path = a.model.to_string_lossy();
    let at_points: Option<Vec<f64>> = if a.at.is_empty() { None } else { Some(a.at.clone()) };

    let (model_in, _) = crate::util::load_model_defining(&ir_path, compile, &a.define)
        .unwrap_or_else(|e| { out.fail(format!("error: {}", e)); });

    // `--params FILE` (repeatable) supplies `fixed_files`, `--param
    // NAME=VALUE` supplies `fixed_cli`, and `--table` the external tables.
    // `eval` has no scenario and no [estimate] set.
    use crate::params_resolver::{ParameterInputs, resolve_parameters, emit_notices};
    use indexmap::{IndexMap, IndexSet};

    let fixed_cli: Vec<(String, f64)> = a.model_overrides.param.iter()
        .map(|p| (p.name.clone(), p.value)).collect();
    let fixed_files: Vec<std::path::PathBuf> = a.model_overrides.params.clone();
    let external = crate::external_inputs::ExternalBindings::from_cli(
        a.model_overrides.table.iter().map(|t| (t.name.clone(), t.path.clone())));
    let ftf: IndexMap<String, f64> = IndexMap::new();
    let fte: IndexSet<String> = IndexSet::new();

    let resolved = resolve_parameters(ParameterInputs {
        model: &model_in,
        scenario: None,
        adhoc_enable: &[],
        adhoc_disable: &[],
        scenario_inline_name: None,
        scenario_inline_set: &[],
        scenario_inline_scale: &[],
        point_overrides: &[],
        fixed_cli: &fixed_cli,
        fixed_files: &fixed_files,
        swept: &[],
        fit_toml_fixed: &ftf,
        fit_toml_estimate: &fte,
        external: &external,
    }).unwrap_or_else(|e| {
        out.fail(format!("error: {}", e.with_flags(crate::params_resolver::FlagStyle::Params)));
    });
    emit_notices(&out, &[&resolved]);
    if log::log_enabled!(log::Level::Debug) {
        for p in &resolved.params {
            if let crate::params_resolver::ResolvedValue::Bound { value, source } = &p.binding {
                log::debug!("eval: param `{}` = {} ({})",
                    p.name, value, source.tag());
            }
        }
        log::debug!("eval: {} parameter(s) in [estimate]: {:?}",
            resolved.estimate_set.len(),
            resolved.estimate_set.iter().collect::<Vec<_>>());
    }
    let model = resolved.model.clone();
    // With an empty [estimate] set every parameter resolves as `Fixed`.
    for p in &resolved.params {
        debug_assert!(matches!(p.role,
            crate::params_resolver::ParameterRole::Fixed { .. }),
            "eval is non-inference; every param must resolve to Fixed");
    }

    let compiled = CompiledModel::new(model.clone())
        .unwrap_or_else(|e| { out.fail(format!("compile error: {}", e)); });
    let params = compiled.default_params.clone();

    if let Some(ref noise_filter) = a.noise {
        let filter = if noise_filter.is_empty() {
            None
        } else {
            Some(noise_filter.as_str())
        };
        eval_noise(&compiled, &params, filter, &out, a.output.as_ref());
        return;
    }

    if let Some(ref map_name) = a.reparameterization {
        eval_reparameterization(&model, &compiled, &params, map_name, &out, a.output.as_ref());
        return;
    }

    let mut resolved: Vec<(String, Expr)> = Vec::new();
    // A define's name is the text before its `=` (or before the `:` of a
    // kind); camdlc has checked that the definition is one scalar `let`.
    let define_names = a.define.iter()
        .map(|d| d.split(['=', ':']).next().unwrap_or_default().trim().to_string());
    for name in a.expr.iter().cloned().chain(define_names) {
        let name = &name;
        match resolve_named_columns(&model, &compiled, name) {
            Ok(columns) => resolved.extend(columns),
            Err(e) => { out.fail(format!("error: {}", e)); }
        }
    }

    let times: Vec<f64> = if let Some(pts) = at_points {
        pts
    } else {
        let mut ts = Vec::new();
        let mut t = a.from;
        while t <= a.to + 1e-9 {
            ts.push(t);
            t += a.every;
        }
        ts
    };

    let int_s = IntState::new(compiled.int_local_to_global.len());
    let real_s = RealState::new(compiled.real_local_to_global.len());

    use std::io::Write;
    let mut w: Box<dyn Write> = match &a.output {
        Some(path) => {
            let f = std::fs::File::create(path)
                .unwrap_or_else(|e| { out.fail(format!("cannot create {}: {}", path.display(), e)); });
            Box::new(std::io::BufWriter::new(f))
        }
        None => Box::new(std::io::BufWriter::new(out.data())),
    };

    write!(w, "t").unwrap();
    for (name, _) in &resolved {
        write!(w, "\t{}", name).unwrap();
    }
    writeln!(w).unwrap();

    for &t in &times {
        write!(w, "{}", t).unwrap();
        let ctx = EvalCtx { model: &compiled, int_s: &int_s, real_s: &real_s, params: &params, t, dt: 0.0, projected: None, aux: None, int_float_override: None, per_eval: None, obs_flows: None, in_observation: false };
        for (name, expr) in &resolved {
            match eval_expr(expr, &ctx) {
                // `{}` writes the shortest decimal that reads back as `val`.
                Ok(val) => write!(w, "\t{}", val).unwrap(),
                Err(e) => {
                    out.fail(format!("error evaluating '{}' at t={}: {:?}", name, t, e));
                }
            }
        }
        writeln!(w).unwrap();
    }
    drop(w);

    if let Some(ref path) = a.output {
        out.say(format_args!("eval written to {}", path.display()));
    }
}

/// Evaluate and display environmental noise process(es) at the supplied
/// parameters and bound external tables (`camdl eval --noise [NAME]`).
fn eval_noise(
    compiled: &CompiledModel,
    params: &[f64],
    filter: Option<&str>,
    out: &crate::out::Out,
    output_path: Option<&std::path::PathBuf>,
) {
    use sim::compiled_model::CompiledNoiseProcess;
    use sim::resolved_expr::{eval_resolved, StagedJointGamma};
    use std::io::Write;

    if compiled.noise_processes.is_empty() {
        out.fail("error: model declares no environmental noise processes (`noise {}`)".to_string());
    }

    let selected: Vec<&CompiledNoiseProcess> = match filter {
        None => compiled.noise_processes.iter().collect(),
        Some(target) => {
            let matches: Vec<&CompiledNoiseProcess> = compiled
                .noise_processes
                .iter()
                .filter(|np| match np {
                    CompiledNoiseProcess::IndependentGamma { name, .. } => name == target,
                    CompiledNoiseProcess::JointGamma(jg) => jg.name == target,
                })
                .collect();
            if matches.is_empty() {
                let avail: Vec<&str> = compiled
                    .noise_processes
                    .iter()
                    .map(|np| match np {
                        CompiledNoiseProcess::IndependentGamma { name, .. } => name.as_str(),
                        CompiledNoiseProcess::JointGamma(jg) => jg.name.as_str(),
                    })
                    .collect();
                out.fail(format!(
                    "error: unknown noise process '{target}'. Declared noise processes: {}",
                    avail.join(", ")
                ));
            }
            matches
        }
    };

    let int_s = IntState::new(compiled.int_local_to_global.len());
    let real_s = RealState::new(compiled.real_local_to_global.len());
    let per_eval_scratch = sim::resolved_expr::stage_per_eval(
        compiled,
        params,
        compiled.model.simulation.t_start,
        compiled.model.simulation.dt.unwrap_or(1.0),
    );
    let ctx = EvalCtx {
        model: compiled,
        int_s: &int_s,
        real_s: &real_s,
        params,
        t: compiled.model.simulation.t_start,
        dt: compiled.model.simulation.dt.unwrap_or(1.0),
        projected: None,
        aux: None,
        int_float_override: None,
        per_eval: per_eval_scratch.as_deref(),
    obs_flows: None, in_observation: false };

    // Evaluate and validate all selected processes BEFORE opening output so
    // an invalid parameter vector fails cleanly with non-zero exit status and
    // no partial output.
    enum EvaluatedNoise<'a> {
        Independent { name: &'a str, q: f64 },
        Joint { jg: &'a sim::compiled_model::CompiledJointGamma, staged: StagedJointGamma },
    }
    let mut evaluated = Vec::with_capacity(selected.len());
    for np in selected {
        match np {
            CompiledNoiseProcess::IndependentGamma { name, sigma_sq, .. } => {
                let q = eval_resolved(sigma_sq, &ctx);
                if !q.is_finite() {
                    let err = sim::error::SimError::InvalidNoiseAllocation {
                        process: name.clone(),
                        reason: sim::error::NoiseAllocationError::NonFiniteIntensity { value: q },
                    };
                    out.fail(format!("error: {err}"));
                }
                if q < 0.0 {
                    let err = sim::error::SimError::InvalidNoiseAllocation {
                        process: name.clone(),
                        reason: sim::error::NoiseAllocationError::NegativeIntensity { value: q },
                    };
                    out.fail(format!("error: {err}"));
                }
                evaluated.push(EvaluatedNoise::Independent { name: name.as_str(), q });
            }
            CompiledNoiseProcess::JointGamma(jg) => {
                let staged = StagedJointGamma::evaluate(jg, &ctx)
                    .unwrap_or_else(|e| out.fail(format!("error: {e}")));
                evaluated.push(EvaluatedNoise::Joint { jg, staged });
            }
        }
    }

    let mut w: Box<dyn Write> = match output_path {
        Some(path) => {
            let f = std::fs::File::create(path)
                .unwrap_or_else(|e| out.fail(format!("cannot create {}: {}", path.display(), e)));
            Box::new(std::io::BufWriter::new(f))
        }
        None => Box::new(std::io::BufWriter::new(out.data())),
    };

    for (idx, item) in evaluated.iter().enumerate() {
        if idx > 0 {
            writeln!(w).unwrap();
        }
        match item {
            EvaluatedNoise::Independent { name, q } => {
                writeln!(w, "Noise process: {name} (independent_gamma, evaluated)").unwrap();
                writeln!(w, "Marginal intensity: q = {q:.4}").unwrap();
            }
            EvaluatedNoise::Joint { jg, staged } => {
                let q = staged.intensity();
                writeln!(w, "Noise process: {} (evaluated)", jg.name).unwrap();
                writeln!(w, "Marginal intensity: q = {q:.4}").unwrap();

                let prefix = format!("{}_", jg.name);
                let labels: Vec<&str> = jg
                    .output_names
                    .iter()
                    .map(|n| n.strip_prefix(&prefix).unwrap_or(n.as_str()))
                    .collect();

                writeln!(w).unwrap();
                writeln!(w, "Components:").unwrap();
                let fracs = staged.fractions();
                for (c_idx, comp) in jg.components.iter().enumerate() {
                    let consumers: Vec<&str> = comp
                        .consumers
                        .iter()
                        .map(|&d| labels[d - jg.base_driver])
                        .collect();
                    let status = if comp.active { "" } else { " [inactive]" };
                    writeln!(
                        w,
                        "  {:<16} w = {:.6}  consumers = [{}]{status}",
                        comp.name,
                        fracs[c_idx],
                        consumers.join(", ")
                    )
                    .unwrap();
                }

                let max_resid = staged
                    .row_sums()
                    .iter()
                    .map(|&r| (r - 1.0).abs())
                    .fold(0.0_f64, f64::max);
                if max_resid > 0.0 {
                    writeln!(w).unwrap();
                    writeln!(w, "Row sums (max |sum - 1| = {max_resid:.2e}):").unwrap();
                    for (i, &r) in staged.row_sums().iter().enumerate() {
                        writeln!(w, "  {:<16} sum = {:.12}", labels[i], r).unwrap();
                    }
                }

                writeln!(w).unwrap();
                if q == 0.0 {
                    writeln!(
                        w,
                        "Nominal variance-sharing matrix (q = 0: all multipliers are identically 1 and Pearson correlation is undefined)"
                    )
                    .unwrap();
                } else {
                    writeln!(w, "Implied correlation matrix:").unwrap();
                }

                let corr = staged.implied_correlation_matrix(jg);
                let label_w = labels.iter().map(|s| s.len()).max().unwrap_or(6).max(6) + 2;
                let col_w = labels.iter().map(|s| s.len()).max().unwrap_or(6).max(8) + 2;

                write!(w, "  {:label_w$}", "").unwrap();
                for lbl in &labels {
                    write!(w, "{lbl:>col_w$}").unwrap();
                }
                writeln!(w).unwrap();
                for (i, lbl) in labels.iter().enumerate() {
                    write!(w, "  {lbl:<label_w$}").unwrap();
                    for j in 0..labels.len() {
                        write!(w, "{:>col_w$.4}", corr[i][j]).unwrap();
                    }
                    writeln!(w).unwrap();
                }
            }
        }
    }
    drop(w);

    if let Some(path) = output_path {
        out.say(format_args!("eval written to {}", path.display()));
    }
}

/// Evaluate and report a declared reparameterization map at the supplied
/// parameter values (`camdl eval --reparameterization NAME`).
fn eval_reparameterization(
    model: &ir::Model,
    compiled: &CompiledModel,
    params: &[f64],
    map_name: &str,
    out: &crate::out::Out,
    output_path: Option<&std::path::PathBuf>,
) {
    use ir::parameter::ParamKind;
    use sim::inference::reparam::{is_narrower_box, kind_domain, CompiledJointMap};
    use std::collections::HashMap;
    use std::io::Write;

    if model.reparameterizations.is_empty() {
        out.fail("error: model declares no reparameterizations (`reparameterizations {}`)".to_string());
    }
    let Some(rp) = model.reparameterizations.iter().find(|r| r.name == map_name) else {
        let avail: Vec<&str> = model.reparameterizations.iter().map(|r| r.name.as_str()).collect();
        out.fail(format!(
            "error: unknown reparameterization '{map_name}'. Declared reparameterizations: {}",
            avail.join(", ")
        ));
    };

    let constants: HashMap<&str, f64> = model
        .constants
        .iter()
        .map(|c| (c.name.as_str(), c.value))
        .collect();

    let mut target_kinds = Vec::with_capacity(rp.targets.len());
    let mut target_boxes = Vec::with_capacity(rp.targets.len());
    let mut target_boxed = Vec::with_capacity(rp.targets.len());
    let mut theta_target = Vec::with_capacity(rp.targets.len());
    for tname in &rp.targets {
        let p = model
            .parameters
            .iter()
            .find(|p| p.name == *tname)
            .unwrap_or_else(|| out.fail(format!("error: target parameter '{tname}' not found in model")));
        let kind = p.param_kind.unwrap_or(ParamKind::Real);
        let (klo, khi) = kind_domain(kind);
        let (lo, hi) = p.bounds().unwrap_or((klo, khi));
        target_kinds.push(kind);
        target_boxes.push((lo, hi));
        target_boxed.push(is_narrower_box(kind, lo, hi));
        let &idx = compiled
            .param_index
            .get(tname.as_str())
            .unwrap_or_else(|| out.fail(format!("error: target parameter '{tname}' missing from compiled index")));
        theta_target.push(params[idx]);
    }

    let joint = CompiledJointMap::compile(rp, &constants, target_kinds, target_boxes.clone())
        .unwrap_or_else(|e| out.fail(format!("error: cannot compile reparameterization '{map_name}': {e}")));
    let report = joint
        .eval_point_report(&theta_target)
        .unwrap_or_else(|e| out.fail(format!("error: {e}")));

    let mut w: Box<dyn Write> = match output_path {
        Some(path) => {
            let f = std::fs::File::create(path)
                .unwrap_or_else(|e| out.fail(format!("cannot create {}: {}", path.display(), e)));
            Box::new(std::io::BufWriter::new(f))
        }
        None => Box::new(std::io::BufWriter::new(out.data())),
    };

    writeln!(w, "Reparameterization: {}", report.map_name).unwrap();
    writeln!(w).unwrap();
    writeln!(w, "Model parameters (input -> reported via to_model(q)):").unwrap();
    for i in 0..report.targets.len() {
        let (lo, hi) = target_boxes[i];
        let boxed = target_boxed[i];
        let in_box = report.model_input[i] > lo && report.model_input[i] < hi;
        let box_str = if boxed {
            format!("  box=[{lo}, {hi}] ({})", if in_box { "inside" } else { "OUTSIDE" })
        } else {
            String::new()
        };
        writeln!(
            w,
            "  {:<16} input = {}  reported = {}{box_str}",
            report.targets[i],
            FmtVal(report.model_input[i]),
            FmtVal(report.model_round_trip[i]),
        )
        .unwrap();
    }

    writeln!(w).unwrap();
    writeln!(w, "Coordinates (q = from_model(theta), z = C^-1(q)):").unwrap();
    for i in 0..report.coordinates.len() {
        writeln!(
            w,
            "  {:<16} q = {}  z = {}  log|d q/d z| = {:.10}",
            report.coordinates[i],
            FmtVal(report.q[i]),
            FmtVal(report.z[i]),
            report.log_det_constraints[i],
        )
        .unwrap();
    }

    writeln!(w).unwrap();
    writeln!(w, "Round-trip errors:").unwrap();
    writeln!(w, "  forward  max|to_model(from_model(theta)) - theta| = {:.3e}", report.model_round_trip_err).unwrap();
    writeln!(w, "  reverse  max|from_model(to_model(q)) - q|         = {:.3e}", report.q_round_trip_err).unwrap();

    writeln!(w).unwrap();
    writeln!(w, "Determinants and reference measures:").unwrap();
    let sign_str = if report.det_sign >= 0 { "+1" } else { "-1" };
    writeln!(w, "  Sign of joint determinant det(d theta / d q): {sign_str}").unwrap();
    writeln!(
        w,
        "  Joint log|det J|        (Lebesgue theta w.r.t. coordinate q): {:.10}  (|det J| = {})",
        report.log_abs_det_joint,
        FmtVal(report.log_abs_det_joint.exp()),
    )
    .unwrap();
    let sum_scalar: f64 = report.log_det_constraints.iter().sum();
    writeln!(
        w,
        "  Sum scalar log|C'(z)|   (coordinate q w.r.t. unconstrained z): {:.10}",
        sum_scalar,
    )
    .unwrap();
    writeln!(
        w,
        "  Combined log|det dθ/dz| (Lebesgue theta w.r.t. unconstrained z): {:.10}  (|det| = {})",
        report.log_abs_det_combined,
        FmtVal(report.log_abs_det_combined.exp()),
    )
    .unwrap();
    writeln!(
        w,
        "  Unit-free rcond(S):     {:.3e}",
        report.unit_free_rcond,
    )
    .unwrap();
    writeln!(
        w,
        "  Central-FD max |S_fd-S|: {:.3e}",
        report.fd_max_err,
    )
    .unwrap();

    writeln!(w).unwrap();
    let k = report.targets.len();
    writeln!(w, "Jacobian J = d theta / d q ({k}x{k}):").unwrap();
    let col_w = 14usize;
    write!(w, "  {:16}", "").unwrap();
    for c in &report.coordinates {
        write!(w, "{c:>col_w$}").unwrap();
    }
    writeln!(w).unwrap();
    for r in 0..k {
        write!(w, "  {:<16}", report.targets[r]).unwrap();
        for c in 0..k {
            write!(w, "{:>col_w$.6}", report.jacobian[r * k + c]).unwrap();
        }
        writeln!(w).unwrap();
    }

    drop(w);
    if let Some(path) = output_path {
        out.say(format_args!("eval written to {}", path.display()));
    }
}

struct FmtVal(f64);

impl std::fmt::Display for FmtVal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = self.0;
        if !v.is_finite() || v == 0.0 {
            return write!(f, "{v}");
        }
        if v.abs() >= 1e-4 && v.abs() < 1e7 {
            write!(f, "{v:.10}")
        } else {
            write!(f, "{v:.6e}")
        }
    }
}
