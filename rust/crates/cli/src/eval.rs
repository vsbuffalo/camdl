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
            log::debug!("eval: param `{}` = {} ({})",
                p.name, p.value, p.source.tag());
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
        .unwrap_or_else(|e| { out.fail(format!("compile error: {:?}", e)); });
    let params = compiled.default_params.clone();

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
        let ctx = EvalCtx { model: &compiled, int_s: &int_s, real_s: &real_s, params: &params, t, dt: 0.0, projected: None, aux: None, int_float_override: None, per_eval: None };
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
