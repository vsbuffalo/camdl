//! What a forecast reads of a data-table forcing after its origin, and what
//! the user states those values are (`--covariate FORCING=STATEMENT`).
//!
//! A forcing read from a data table (births, population, a vaccination
//! schedule) is an input at every time, and after a forecast origin its values
//! are fixed in advance, observed later, or missing; camdl cannot tell which.
//! A forecast made with values observed after its origin is an after-the-fact
//! evaluation. So before any filter runs, [`classify`] decides for each forcing
//! of the model whether the forecast reads its table after the origin within
//! its reach, and [`Covariates::resolve`] refuses the forecast unless every
//! such forcing has a statement, and refuses a statement for a forcing that
//! needs none (`docs/camdl-run-spec.md`, "Forcings read after the origin").
//!
//! "After the origin" is judged on the table's argument: a forcing with a lag
//! `ℓ` reads its table at `t − ℓ`, so a run to the end of a forecast from
//! origin `o` with reach `h` reads arguments up to `o + h − ℓ`, and reads none
//! after `o` while `h ≤ ℓ`. A negative lag would read arguments after `o` from
//! model times before it; the compiler refuses one (E424), so only IR built
//! directly carries it. A lag that is a parameter differs between draws, and
//! each phase of a forecast, the fit's included, is judged at the lags of the
//! draws it runs ([`LagBound::Draws`]): over them it reads arguments up to
//! `o + h − ℓ_min`. A fit's own record, made before it has draws, judges a
//! parameter lag at 0 ([`LagBound::AtLeastZero`]). A cubic spline's value at every argument
//! depends on every row, so a spline table with a row after the origin is read
//! after it whatever the lag.
//!
//! The statements enter the prediction's identity
//! ([`crate::fit::predict::ForecastKey::covariates`]). `hold` is applied to
//! the compiled models the forecast runs ([`Covariates::apply_holds`]): the
//! engine evaluates a held forcing as it is defined at and before the origin
//! and returns its value at the origin after it
//! ([`sim::compiled_model::HeldAfter`]), so the filtering before the origin is
//! the same, bit for bit, as without the hold.

use std::collections::{BTreeMap, HashSet};

use sim::compiled_model::CompiledTimeFuncKind;
use sim::resolved_expr::ResolvedExpr;

use crate::args::types::{Availability, CovariateSpec, CovariateStatement};
use crate::fit::input_labels::REALISED_COVARIATES;
use sim::time::TIME_TIE_EPS;

/// How a table forcing passes between its rows (`interpolated`'s `method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TableMethod {
    Linear,
    /// Each value held until the next row.
    Constant,
    /// A natural cubic spline through the rows: its value at every time
    /// depends on every row.
    Spline,
}

/// The lag a computation over a forcing's table is judged at. A computation
/// over model times `[a, b]` reads the arguments `[a − ℓ, b − ℓ]`; with a lag
/// that differs between draws, the computation over all of them reads within
/// the hull `[a − ℓ_max, b − ℓ_min]`, which is exact at its upper end.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum LagBound {
    None,
    /// A constant lag: a model time `t` reads the table at `t − ℓ`, after the
    /// origin for every `t > origin + ℓ`. A compiled model's constant lag is
    /// at least 0; a negative one comes only from IR built directly.
    Constant(f64),
    /// A lag that is a parameter, over the draws a prediction runs, each
    /// evaluated from its parameter vector: `min ≤ max`.
    Draws { min: f64, max: f64 },
    /// A lag that is a parameter, judged at 0, the smallest lag the compiler
    /// allows (E425). A fit's posterior draws depend on the likelihood at
    /// every lag the prior allows, through its normalizing constant, so a
    /// fit is judged here whatever lags its draws have.
    AtLeastZero,
}

impl LagBound {
    /// The bound of `tf`'s lag: its constant, or for a parameter lag the
    /// range `draw_lags` gives for `forcing`, and 0 when it gives none (the
    /// fit's judgement, which reads at least as far as any draw).
    fn of(
        tf: &sim::compiled_model::CompiledTimeFunc,
        forcing: &str,
        draw_lags: Option<&BTreeMap<String, (f64, f64)>>,
    ) -> LagBound {
        match &tf.lag {
            None => LagBound::None,
            Some(ResolvedExpr::Const(l)) => LagBound::Constant(*l),
            Some(_) => match draw_lags.and_then(|m| m.get(forcing)) {
                Some(&(min, max)) => LagBound::Draws { min, max },
                None => LagBound::AtLeastZero,
            },
        }
    }

    /// The smallest and the largest lag.
    fn range(self) -> (f64, f64) {
        match self {
            LagBound::None | LagBound::AtLeastZero => (0.0, 0.0),
            LagBound::Constant(l) => (l, l),
            LagBound::Draws { min, max } => (min, max),
        }
    }

    /// Whether the lag is a parameter.
    fn is_parameter(self) -> bool {
        matches!(self, LagBound::Draws { .. } | LagBound::AtLeastZero)
    }

    /// The last table argument a run to `reach_end` evaluates under any of
    /// the lags: `reach_end − ℓ_min`.
    fn last_argument(self, reach_end: f64) -> f64 {
        reach_end - self.range().0
    }

    /// Why `hold` cannot be applied under this lag, if it cannot. A hold of
    /// the table from the origin changes only arguments after the origin. A
    /// model time `t` at or before the origin reads the argument `t − ℓ`,
    /// which is at or before the origin for every `ℓ ≥ 0`, so under no lag, a
    /// lag of 0 or more, or a parameter lag (at least 0), the hold leaves
    /// every value at and before the origin as it is. Only a negative lag
    /// reads the table after the origin from model times before it.
    fn refuses_hold(self) -> Option<String> {
        match self {
            // The compiler refuses a negative constant lag (E424); this arm
            // serves IR built directly.
            LagBound::Constant(l) if l < 0.0 => Some(format!("its lag, {}, is negative", crate::quantile::fmt_time(l))),
            LagBound::None | LagBound::Constant(_) | LagBound::Draws { .. } | LagBound::AtLeastZero => None,
        }
    }

    /// The `lag` of a forcing's `forecast.json` entry.
    fn manifest(self) -> serde_json::Value {
        match self {
            LagBound::None => serde_json::Value::Null,
            LagBound::Constant(l) => serde_json::json!(l),
            LagBound::Draws { min, max } => {
                serde_json::json!({ "kind": "parameter", "draws": { "min": min, "max": max } })
            }
            LagBound::AtLeastZero => serde_json::json!({ "kind": "parameter", "judged_at": 0.0 }),
        }
    }
}

/// The range of each parameter lag over `param_sets`, the parameter vectors
/// of the draws a prediction runs, by forcing: the lag `compiled`'s engine
/// evaluates, for every forcing whose lag is not a constant. A lag reads
/// no state and no time (E425), so it is evaluated once per draw.
pub(crate) fn draw_lags(compiled: &sim::CompiledModel, param_sets: &[Vec<f64>]) -> Result<BTreeMap<String, (f64, f64)>, String> {
    let mut out = BTreeMap::new();
    for (name, &idx) in &compiled.time_func_index {
        let tf = &compiled.time_func_cache[idx];
        let Some(lag) = tf.lag.as_ref().filter(|l| !matches!(l, ResolvedExpr::Const(_))) else { continue };
        let mut range = (f64::INFINITY, f64::NEG_INFINITY);
        for params in param_sets {
            let (int_s, real_s) = compiled
                .initial_state_mean(params)
                .map_err(|e| format!("evaluating the lag of forcing `{name}` at a draw: {e:?}"))?;
            let ctx = sim::propensity::EvalCtx {
                model: compiled, int_s: &int_s, real_s: &real_s, params,
                t: compiled.model.simulation.t_start, dt: 0.0, projected: None, aux: None,
                int_float_override: None, per_eval: None,
            obs_flows: None, in_observation: false };
            let l = sim::resolved_expr::eval_resolved(lag, &ctx);
            if !l.is_finite() {
                return Err(format!("forcing `{name}`: its lag is {l} at a draw"));
            }
            range = (range.0.min(l), range.1.max(l));
        }
        if !param_sets.is_empty() {
            out.insert(name.clone(), range);
        }
    }
    Ok(out)
}

/// A computation of a forecast that reads a forcing's table: the fit that
/// computed its parameters, over the training rows from the start of the run
/// to the training extent; the filter through the conditioning rows to the
/// origin; and the simulation from the origin to the end of the reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Phase {
    Fit,
    Conditioning,
    Forward,
}

/// The rows of a table after the forecast origin that each phase depends on,
/// by their times; a phase that depends on none is absent.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct AfterOrigin(BTreeMap<Phase, Vec<f64>>);

impl AfterOrigin {
    /// The rows after the origin `phase` depends on; empty for none.
    pub(crate) fn rows(&self, phase: Phase) -> &[f64] {
        self.0.get(&phase).map_or(&[], Vec::as_slice)
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The times that bound a forecast's three phases: the start of the run, the
/// training extent (the end of the last training row), the origin, and the
/// end of the reach.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ForecastSpan {
    pub t_start: f64,
    pub extent: f64,
    pub origin: f64,
    pub reach_end: f64,
}

/// A table forcing some phase of the forecast reads in a way that depends on
/// its rows after the origin.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TableRead {
    pub method: TableMethod,
    /// The times of the table's first and last rows, in model time.
    pub first: f64,
    pub end: f64,
    pub lag: LagBound,
    /// The `data = "path"` the forcing's table was read from, as written in
    /// the model; `None` for a table bound at run time or written inline.
    pub source: Option<String>,
    /// The SHA-256 of the table's rows as the forecast reads them: each row's
    /// time and value as the bits of an `f64`.
    pub rows_sha256: String,
    /// The forcing's value at the origin, the value `hold` carries forward.
    pub value_at_origin: f64,
    /// The rows after the origin each phase depends on.
    pub after_origin: AfterOrigin,
    /// The rows the value at the origin depends on, the rows `hold` would
    /// carry forward.
    pub value_at_origin_rows: Vec<f64>,
    /// The last table argument the simulation after the origin reads,
    /// `reach_end − ℓ_min`. Past `end` its values are the table's last row's,
    /// extrapolated.
    pub reads_to: f64,
}

impl TableRead {
    /// The span of table arguments after its last row the simulation reads,
    /// `(end, reads_to)`, or `None` when it reads none.
    fn extrapolated(&self) -> Option<(f64, f64)> {
        (self.reads_to > self.end + TIME_TIE_EPS).then_some((self.end, self.reads_to))
    }
}

/// Why a forcing needs no statement.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Unread {
    /// A periodic kind, defined for all time by the model.
    DefinedForAllTime { kind: &'static str },
    /// A `piecewise` forcing: its values are declared in the model, and it
    /// holds its last value after its last breakpoint. `in_reach` holds its
    /// breakpoints after the origin within the reach.
    Piecewise { in_reach: Vec<f64>, last: Option<f64> },
    /// A `bspline`: a curve with coefficients over a window, not a table.
    Window,
    /// A table whose last row is at or before the origin, which the
    /// simulation after the origin reads at no argument after the origin.
    TableEndsByOrigin { end: f64 },
    /// A lagged table whose lag, the smallest over the draws for a parameter
    /// lag, is at least the reach.
    WithinLag { lag: LagBound },
    /// A step table (`method = constant`) whose next row after the origin is
    /// past the reach, so the forecast reads only the value at the origin.
    NoStepInReach { next: f64 },
    /// A table forcing referenced only inside `init {}` (evaluated exclusively
    /// at `t_start`), whose evaluation at `t_start` depends on no row after
    /// the origin.
    InitOnly,
}

/// One forcing of the model, as a forecast reads it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Reading {
    pub forcing: String,
    pub kind: ReadKind,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ReadKind {
    /// A phase of the forecast depends on a row of the table after the
    /// origin: a statement is required. The fit's dependence counts as the
    /// others do, since a statement says when the rows became known, which is
    /// the same fact whichever computation reads them; no statement removes
    /// the dependence from the parameters.
    Table(TableRead),
    /// A table whose last row is at or before the origin, which the
    /// simulation after the origin reads at arguments after the origin: its
    /// values there are its last row's, extrapolated, with no row to be
    /// prospective or realised. Only `hold`, which carries the value at the
    /// origin (that last value) forward, states them.
    Extrapolated(TableRead),
    NoStatement(Unread),
}

/// Where each declared forcing of `model` is referenced: inside `init {}`
/// (evaluated exclusively at `t_start`) versus any post-init runtime site
/// (transitions, noise, ODEs, interventions, observations, balance, forcing
/// lags/definitions). References are chased transitively through `bindings`,
/// `per_eval_bindings`, and `derived_compartments`.
struct ForcingUsage {
    read_in_init: HashSet<String>,
    read_after_init: HashSet<String>,
}

impl ForcingUsage {
    fn is_init_only(&self, name: &str) -> bool {
        self.read_in_init.contains(name) && !self.read_after_init.contains(name)
    }
}

fn collect_expr_forcings(
    expr: &ir::expr::Expr,
    model: &ir::Model,
    out: &mut HashSet<String>,
    visited: &mut HashSet<(&'static str, String)>,
) {
    use ir::expr::Expr;
    match expr {
        Expr::TimeFunc(w) => {
            out.insert(w.time_func.name.clone());
        }
        Expr::ForcingBasis(w) => {
            out.insert(w.forcing_basis.name.clone());
        }
        Expr::BindingRef(w) => {
            if visited.insert(("binding", w.binding_ref.clone())) {
                if let Some(b) = model.bindings.iter().find(|b| b.name == w.binding_ref) {
                    collect_expr_forcings(&b.expr, model, out, visited);
                }
            }
        }
        Expr::PerEvalRef(w) => {
            if visited.insert(("per_eval", w.per_eval_ref.clone())) {
                if let Some(b) = model.per_eval_bindings.iter().find(|b| b.name == w.per_eval_ref) {
                    collect_expr_forcings(&b.expr, model, out, visited);
                }
            }
        }
        Expr::Pop(w) => {
            if visited.insert(("derived", w.pop.clone())) {
                if let Some(dc) = model.derived_compartments.iter().find(|dc| dc.name == w.pop) {
                    collect_expr_forcings(&dc.expr, model, out, visited);
                }
            }
        }
        Expr::PopSum(w) => {
            for c in &w.pop_sum {
                if visited.insert(("derived", c.clone())) {
                    if let Some(dc) = model.derived_compartments.iter().find(|dc| dc.name == *c) {
                        collect_expr_forcings(&dc.expr, model, out, visited);
                    }
                }
            }
        }
        Expr::BinOp(w) => {
            collect_expr_forcings(&w.bin_op.left, model, out, visited);
            collect_expr_forcings(&w.bin_op.right, model, out, visited);
        }
        Expr::UnOp(w) => collect_expr_forcings(&w.un_op.arg, model, out, visited),
        Expr::Cond(w) => {
            collect_expr_forcings(&w.cond.pred, model, out, visited);
            collect_expr_forcings(&w.cond.then, model, out, visited);
            collect_expr_forcings(&w.cond.else_, model, out, visited);
        }
        Expr::TableLookup(w) => {
            for idx in &w.table_lookup.indices {
                collect_expr_forcings(idx, model, out, visited);
            }
        }
        Expr::UncheckedDim(w) => collect_expr_forcings(&w.unchecked_dim.inner, model, out, visited),
        Expr::Reduce(w) => {
            for item in &w.reduce {
                collect_expr_forcings(item, model, out, visited);
            }
        }
        Expr::Const(_)
        | Expr::Param(_)
        | Expr::ConstRef(_)
        | Expr::Time(_)
        | Expr::Dt(_)
        | Expr::Projected(_)
        | Expr::UnitLiteral(_)
        | Expr::ObsColumnRef(_)
        | Expr::ObsFlowRef(_)
        | Expr::ObsAnchor(_) => {}
    }
}

fn forcing_usage(model: &ir::Model) -> ForcingUsage {
    use ir::deriv::Differentiable;
    use ir::intervention::{Action, InterventionSchedule, ScheduleEntry};
    use ir::model::{InitCountLaw, InitSpec};
    use ir::observation::{Likelihood, Projection};
    use ir::transition::{DrawMethod, NoiseProcess, VarianceAllocation};

    let mut read_in_init = HashSet::new();
    let mut init_visited = HashSet::new();
    for spec in model.initial_conditions.0.values() {
        match spec {
            InitSpec::Deterministic(e) => {
                collect_expr_forcings(e, model, &mut read_in_init, &mut init_visited);
            }
            InitSpec::Count(law) => {
                for (_, d) in law.diffables() {
                    collect_expr_forcings(&d.expr, model, &mut read_in_init, &mut init_visited);
                }
                if let InitCountLaw::Binomial(b) = law {
                    collect_expr_forcings(&b.n, model, &mut read_in_init, &mut init_visited);
                }
            }
            InitSpec::Real(law) => {
                for (_, d) in law.diffables() {
                    collect_expr_forcings(&d.expr, model, &mut read_in_init, &mut init_visited);
                }
            }
        }
    }

    let mut read_after_init = HashSet::new();
    let mut dyn_visited = HashSet::new();
    let mut walk = |e: &ir::expr::Expr| {
        collect_expr_forcings(e, model, &mut read_after_init, &mut dyn_visited);
    };

    for tr in &model.transitions {
        walk(&tr.rate);
        if let DrawMethod::Overdispersed { sigma_sq, .. } = &tr.draw_method {
            walk(sigma_sq);
        }
        if let Some(lin) = &tr.lineage {
            for (_, w) in &lin.parent_pool_weights {
                walk(w);
            }
        }
    }
    for np in &model.noise_processes {
        walk(np.sigma_sq());
        if let NoiseProcess::JointGamma {
            allocation: VarianceAllocation::Components { components },
            ..
        } = np
        {
            for c in components {
                walk(&c.fraction);
            }
        }
    }
    for eq in &model.ode_equations {
        walk(&eq.derivative);
    }
    for iv in &model.interventions {
        if let Some(sched) = iv.fire.schedule() {
            match sched {
                InterventionSchedule::AtTimesExpr(es) => {
                    for e in es {
                        walk(e);
                    }
                }
                InterventionSchedule::AtUnbound(es) => {
                    for entry in es {
                        if let ScheduleEntry::Time(e) = entry {
                            walk(e);
                        }
                    }
                }
                InterventionSchedule::AtTimes(_) | InterventionSchedule::Recurring(_) => {}
            }
        }
        for action in &iv.actions {
            match action {
                Action::FractionTransfer(a) => walk(&a.fraction),
                Action::AbsoluteTransfer(a) => walk(&a.count),
                Action::GroupedTransfer(a) => walk(a.amount_expr()),
                Action::Set(a) => walk(&a.value),
                Action::Add(a) => walk(&a.count),
            }
        }
    }
    for obs in &model.observations {
        match &obs.projection {
            Projection::DerivedExpr(e) => walk(e),
            Projection::FlowBindings { projected: Some(e), .. } => walk(e),
            Projection::CumulativeFlow(_)
            | Projection::CumulativeFlowSum(_)
            | Projection::FlowRatio { .. }
            | Projection::FlowBindings { projected: None, .. }
            | Projection::CurrentPop(_)
            | Projection::CurrentPopSum(_) => {}
        }
        for (_, d) in obs.likelihood.diffables() {
            walk(&d.expr);
        }
        match &obs.likelihood {
            Likelihood::Binomial(b) => walk(&b.n),
            Likelihood::BetaBinomial(bb) => walk(&bb.n),
            Likelihood::NegBinomial(_)
            | Likelihood::Poisson(_)
            | Likelihood::Normal(_)
            | Likelihood::Beta(_)
            | Likelihood::Bernoulli(_)
            | Likelihood::ZeroInflatedNegBinomial(_) => {}
        }
    }
    if let Some(bal) = &model.balance {
        walk(&bal.expr);
    }
    for tf in &model.time_functions {
        if let Some(lag) = &tf.lag {
            walk(lag);
        }
    }

    ForcingUsage { read_in_init, read_after_init }
}

/// Each forcing of `compiled` (whose declarations are `model`'s), as the
/// phases of a forecast over `span` read it. Each phase over model times
/// `[a, b]` reads the table's arguments `[a − ℓ_max, b − ℓ_min]`, and
/// [`rows_read`] gives the rows the values there depend on. Each phase judges
/// a parameter lag at its range over the draws the forecast runs,
/// `draw_lags` ([`draw_lags`]), the values its computations used. A forcing
/// referenced only inside `init {}` is evaluated exclusively at `t_start`, so
/// it is judged over `[t_start − ℓ_max, t_start − ℓ_min]` rather than after
/// the forecast origin.
pub(crate) fn classify(
    model: &ir::Model,
    compiled: &sim::CompiledModel,
    span: ForecastSpan,
    draw_lags: &BTreeMap<String, (f64, f64)>,
) -> Vec<Reading> {
    let ForecastSpan { t_start, extent, origin, reach_end } = span;
    let usage = forcing_usage(model);
    model
        .time_functions
        .iter()
        .filter_map(|decl| {
            let idx = *compiled.time_func_index.get(decl.name.as_str())?;
            let tf = &compiled.time_func_cache[idx];
            let init_only = usage.is_init_only(&decl.name);
            let lag = LagBound::of(tf, &decl.name, Some(draw_lags));
            // The last table argument the run reads, up to the reach's end
            // (or at `t_start` alone when the forcing is only read in `init`).
            let reach_arg = if init_only { lag.last_argument(t_start) } else { lag.last_argument(reach_end) };
            // The breakpoints a note names are those within the reach in
            // model time, which for a parameter lag is judged with none.
            let note_arg = if lag.is_parameter() { reach_end } else { reach_arg };
            let after_origin = |t: f64| t > origin + TIME_TIE_EPS;
            let kind = match &tf.kind {
                CompiledTimeFuncKind::Sinusoidal { .. } => ReadKind::NoStatement(Unread::DefinedForAllTime { kind: "sinusoidal" }),
                CompiledTimeFuncKind::Periodic { .. } => ReadKind::NoStatement(Unread::DefinedForAllTime { kind: "periodic" }),
                CompiledTimeFuncKind::Fourier { .. } => ReadKind::NoStatement(Unread::DefinedForAllTime { kind: "fourier" }),
                CompiledTimeFuncKind::PeriodicSpline(_) => {
                    ReadKind::NoStatement(Unread::DefinedForAllTime { kind: "periodic_spline" })
                }
                CompiledTimeFuncKind::BSpline(_) => ReadKind::NoStatement(Unread::Window),
                CompiledTimeFuncKind::Piecewise { breakpoints, .. } => ReadKind::NoStatement(Unread::Piecewise {
                    in_reach: if init_only {
                        Vec::new()
                    } else {
                        breakpoints.iter().copied().filter(|&b| after_origin(b) && b <= note_arg + TIME_TIE_EPS).collect()
                    },
                    last: breakpoints.last().copied(),
                }),
                CompiledTimeFuncKind::Interpolated { times, values } => {
                    table(TableMethod::Linear, times, values, sim::propensity::interpolated_value(times, values, origin))
                }
                CompiledTimeFuncKind::Constant { times, values } => {
                    table(TableMethod::Constant, times, values, sim::propensity::constant_value(times, values, origin))
                }
                CompiledTimeFuncKind::CubicSpline(s) => table(TableMethod::Spline, &s.xs, &s.ys, s.eval(origin)),
            };
            // A table is read in a way that depends on its rows after the
            // origin when the values some phase takes depend on one. A table
            // with no row after the origin that the simulation reads after it
            // is read past its end. Otherwise the reason no statement is
            // needed is the first that applies: read only in `init {}`; the
            // table has no row after the origin; the last argument read is at
            // or before the origin; or, for a step table, its next row is past
            // the last argument.
            let kind = match kind {
                ReadKind::Table(t) => {
                    let times = table_times(&tf.kind);
                    let (min, max) = lag.range();
                    let after = |window: ArgumentWindow| -> Vec<f64> {
                        rows_read(t.method, times, window).into_iter().filter(|&x| after_origin(x)).collect()
                    };
                    let after_origin_by_phase = if init_only {
                        AfterOrigin(
                            [(Phase::Fit, after(ArgumentWindow { lo: t_start - max, hi: t_start - min }))]
                                .into_iter()
                                .filter(|(_, rows)| !rows.is_empty())
                                .collect(),
                        )
                    } else {
                        AfterOrigin(
                            [
                                (Phase::Fit, after(ArgumentWindow { lo: t_start - max, hi: extent - min })),
                                (Phase::Conditioning, after(ArgumentWindow { lo: t_start - max, hi: origin - min })),
                                (Phase::Forward, after(ArgumentWindow { lo: origin - max, hi: reach_arg })),
                            ]
                            .into_iter()
                            .filter(|(_, rows)| !rows.is_empty())
                            .collect(),
                        )
                    };
                    let read = |rows: AfterOrigin| TableRead {
                        lag,
                        source: decl.data_source.as_ref().map(|d| d.path.clone()),
                        after_origin: rows,
                        value_at_origin_rows: rows_read(t.method, times, ArgumentWindow { lo: origin, hi: origin }),
                        reads_to: reach_arg,
                        ..t.clone()
                    };
                    match times.iter().copied().find(|&x| after_origin(x)) {
                        _ if !after_origin_by_phase.is_empty() => ReadKind::Table(read(after_origin_by_phase)),
                        None if after_origin(reach_arg) => ReadKind::Extrapolated(read(AfterOrigin::default())),
                        _ if init_only => ReadKind::NoStatement(Unread::InitOnly),
                        None => ReadKind::NoStatement(Unread::TableEndsByOrigin { end: t.end }),
                        Some(_) if !after_origin(reach_arg) => ReadKind::NoStatement(Unread::WithinLag { lag }),
                        Some(next) => ReadKind::NoStatement(Unread::NoStepInReach { next }),
                    }
                }
                other => other,
            };
            Some(Reading { forcing: decl.name.clone(), kind })
        })
        .collect()
}

/// An interval of a table's arguments `t − lag`, `lo ≤ hi` for a non-empty
/// one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ArgumentWindow {
    pub lo: f64,
    pub hi: f64,
}

/// The times of the rows of a table, by `method`, through rows at `times`
/// (increasing), that its values at the arguments in `window` depend on:
///
/// - `spline`: every row, for a non-empty window, since a natural cubic
///   spline's value at every argument depends on every row;
/// - `linear`: each row within the window; for an end of the window strictly
///   between two rows, both; the first row when the window starts before it,
///   and the last when it ends after it, since a table holds its end rows'
///   values beyond them;
/// - `constant`: the row at or before the window's start (the first row when
///   the window starts before it) and every row after its start through its
///   end.
///
/// An argument within [`TIME_TIE_EPS`] of a row is at that row. Every
/// judgement of what a forecast or a fit reads of a table is this function
/// over the window of arguments its model times read.
pub(crate) fn rows_read(method: TableMethod, times: &[f64], window: ArgumentWindow) -> Vec<f64> {
    let ArgumentWindow { lo, hi } = window;
    let n = times.len();
    if n == 0 || lo > hi + TIME_TIE_EPS {
        return Vec::new();
    }
    let at = |x: f64, t: f64| (x - t).abs() <= TIME_TIE_EPS;
    // The rows an argument `x` alone reads.
    let point = |x: f64| -> Vec<usize> {
        match times.iter().position(|&t| at(x, t)) {
            Some(i) => vec![i],
            None if x < times[0] => vec![0],
            None if x > times[n - 1] => vec![n - 1],
            None => {
                let next = times.iter().position(|&t| t > x).expect("x lies between two rows");
                match method {
                    TableMethod::Linear => vec![next - 1, next],
                    TableMethod::Constant => vec![next - 1],
                    TableMethod::Spline => (0..n).collect(),
                }
            }
        }
    };
    let mut read: Vec<usize> = match method {
        TableMethod::Spline => (0..n).collect(),
        TableMethod::Linear | TableMethod::Constant => {
            let mut v = point(lo);
            v.extend(point(hi));
            v.extend((0..n).filter(|&i| times[i] > lo + TIME_TIE_EPS && times[i] < hi - TIME_TIE_EPS));
            v
        }
    };
    read.sort_unstable();
    read.dedup();
    read.into_iter().map(|i| times[i]).collect()
}

/// A table forcing whose values before a cut depend on its rows after it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PreCutDependence {
    pub forcing: String,
    pub method: TableMethod,
    /// How many table rows after the cut the values before it depend on.
    pub rows_after_cut: usize,
}

/// Each table forcing of `compiled` (whose declarations are `model`'s) whose
/// values at model times from `t_start` up to `cut`, a fit's training extent,
/// depend on table rows after `cut`: a fit with such a forcing uses, before
/// its cut, information from after it. The judgement is [`rows_read`] over the
/// arguments `t − lag` those model times read, `[t_start − ℓ, cut − ℓ]`, a lag
/// that is a parameter taken as 0 ([`LagBound::AtLeastZero`]): the fit has no
/// draws yet to judge it at, as a forecast's fit phase does ([`classify`]). A
/// negative lag, which only IR built directly
/// carries (the compiler refuses one, E424), reads arguments after the cut
/// from model times before it.
///
/// A label only: this changes no value and refuses nothing.
pub(crate) fn fit_dependence(
    model: &ir::Model,
    compiled: &sim::CompiledModel,
    cut: f64,
    t_start: f64,
) -> Vec<PreCutDependence> {
    let after = |t: f64| t > cut + TIME_TIE_EPS;
    let usage = forcing_usage(model);
    model
        .time_functions
        .iter()
        .filter_map(|decl| {
            let tf = &compiled.time_func_cache[*compiled.time_func_index.get(decl.name.as_str())?];
            let (method, times) = match &tf.kind {
                CompiledTimeFuncKind::Interpolated { times, .. } => (TableMethod::Linear, times.as_slice()),
                CompiledTimeFuncKind::Constant { times, .. } => (TableMethod::Constant, times.as_slice()),
                CompiledTimeFuncKind::CubicSpline(s) => (TableMethod::Spline, s.xs.as_slice()),
                _ => return None,
            };
            if t_start > cut + TIME_TIE_EPS {
                return None;
            }
            let (min, max) = LagBound::of(tf, &decl.name, None).range();
            let hi = if usage.is_init_only(&decl.name) { t_start - min } else { cut - min };
            let window = ArgumentWindow { lo: t_start - max, hi };
            let n = rows_read(method, times, window).into_iter().filter(|&x| after(x)).count();
            (n > 0).then(|| PreCutDependence { forcing: decl.name.clone(), method, rows_after_cut: n })
        })
        .collect()
}

impl PreCutDependence {
    /// The note a fit prints, naming the cut as `cut_name`.
    pub(crate) fn note(&self, cut_at: &str, cut_name: &str) -> String {
        format!(
            "forcing `{}` ({} table): values before the cut ({cut_at}, {cut_name}) depend on {} row{} after it",
            self.forcing,
            self.method.as_str(),
            self.rows_after_cut,
            if self.rows_after_cut == 1 { "" } else { "s" }
        )
    }

    /// The record a fit's `fit.meta.json` holds.
    pub(crate) fn record(&self, cut: crate::run_meta::TimePoint) -> crate::run_meta::ForcingInterpolationRecord {
        crate::run_meta::ForcingInterpolationRecord {
            forcing: self.forcing.clone(),
            method: self.method.as_str().to_string(),
            cut,
            rows_after_cut: self.rows_after_cut,
        }
    }
}

impl TableMethod {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            TableMethod::Linear => "linear",
            TableMethod::Constant => "constant",
            TableMethod::Spline => "spline",
        }
    }
}

fn table(method: TableMethod, times: &[f64], values: &[f64], value_at_origin: f64) -> ReadKind {
    let mut rows = String::new();
    for (t, v) in times.iter().zip(values) {
        rows += &format!("{:016x}\t{:016x}\n", t.to_bits(), v.to_bits());
    }
    ReadKind::Table(TableRead {
        method,
        first: times.first().copied().unwrap_or(f64::NAN),
        end: times.last().copied().unwrap_or(f64::NAN),
        lag: LagBound::None,
        source: None,
        rows_sha256: crate::hashing::sha256_hex(rows.as_bytes()),
        value_at_origin,
        after_origin: AfterOrigin::default(),
        value_at_origin_rows: Vec::new(),
        reads_to: f64::NAN,
    })
}

fn table_times(kind: &CompiledTimeFuncKind) -> &[f64] {
    match kind {
        CompiledTimeFuncKind::Interpolated { times, .. } | CompiledTimeFuncKind::Constant { times, .. } => times,
        CompiledTimeFuncKind::CubicSpline(s) => &s.xs,
        _ => &[],
    }
}

/// How the messages of one forecast name its times.
pub(crate) struct ReachContext<'a> {
    pub origin: f64,
    /// `origin + horizon`.
    pub reach_end: f64,
    pub calendar: &'a ir::caltime::CalendarAxis,
}

impl ReachContext<'_> {
    /// A time as a message writes it: its date under a calendar origin,
    /// otherwise `t = …` in model time.
    fn at(&self, t: f64) -> String {
        match self.calendar.date_of(t) {
            Some(d) => d.into_string(),
            None => format!("t = {}", crate::quantile::fmt_time(t)),
        }
    }

    /// A duration in model time units.
    fn span(&self, d: f64) -> String {
        format!("{} {}", crate::quantile::fmt_time(d), self.calendar.time_unit.as_str())
    }
}

/// One stated forcing.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Stated {
    pub forcing: String,
    pub statement: CovariateStatement,
    pub table: TableRead,
}

/// One origin's classified forcings and message context, for rolling-origin
/// covariate resolution across `--origins`.
pub(crate) struct OriginReadings<'a> {
    pub label: &'a str,
    pub readings: Vec<Reading>,
    pub ctx: ReachContext<'a>,
}

/// Per-origin `--covariate` lists resolved for a `--origins` forecast, plus
/// one-line notes for any statement that applies only to a proper subset of
/// the origins.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedOriginCovariates {
    pub per_origin: Vec<Vec<CovariateSpec>>,
    pub notes: Vec<String>,
}

/// The statements of one forecast, and the notes on the forcings that need
/// none.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Covariates {
    /// In the model's order of forcings.
    pub stated: Vec<Stated>,
    pub notes: Vec<String>,
}

impl Covariates {
    /// Resolve one `--covariate` list across every origin of a `--origins`
    /// rolling forecast.
    ///
    /// A `--covariate FORCING=STATEMENT` is accepted whenever at least one
    /// origin depends on rows of `FORCING` after that origin, applied to the
    /// origins that require a statement for `FORCING`, and omitted from the
    /// per-origin argument list where `FORCING` classifies as
    /// `ReadKind::NoStatement(_)` so each stored origin prediction keeps the
    /// exact same identity as a standalone single-origin `predict --origin`.
    /// Unknown forcings, duplicates, forcings that need no statement at any
    /// origin, and per-origin incompatibilities (such as a missing statement,
    /// `hold` on a spline, or `realised` past a table's end) are all refused
    /// before any filter runs.
    pub(crate) fn resolve_origins(
        origins: &[OriginReadings<'_>],
        specs: &[CovariateSpec],
    ) -> Result<ResolvedOriginCovariates, String> {
        let Some(first) = origins.first() else {
            return Ok(ResolvedOriginCovariates { per_origin: Vec::new(), notes: Vec::new() });
        };
        if origins.len() == 1 {
            Self::resolve(&first.readings, specs, &first.ctx)
                .map_err(|e| format!("origin {}: {e}", first.label))?;
            return Ok(ResolvedOriginCovariates {
                per_origin: vec![specs.to_vec()],
                notes: Vec::new(),
            });
        }

        let mut seen: HashSet<&str> = HashSet::new();
        let mut notes = Vec::new();
        for s in specs {
            if !first.readings.iter().any(|r| r.forcing == s.forcing) {
                let names: Vec<&str> = first.readings.iter().map(|r| r.forcing.as_str()).collect();
                return Err(format!(
                    "--covariate {}={}: the model has no forcing `{}`{}.",
                    s.forcing,
                    s.statement.as_str(),
                    s.forcing,
                    if names.is_empty() {
                        "; it declares none".to_string()
                    } else {
                        format!("; its forcings are {}", names.join(", "))
                    }
                ));
            }
            if !seen.insert(s.forcing.as_str()) {
                return Err(format!("--covariate names forcing `{}` twice; state it once.", s.forcing));
            }
            let needed_count = origins
                .iter()
                .filter(|o| {
                    o.readings
                        .iter()
                        .find(|r| r.forcing == s.forcing)
                        .is_some_and(|r| !matches!(r.kind, ReadKind::NoStatement(_)))
                })
                .count();
            if needed_count == 0 {
                let reasons: Vec<String> = origins
                    .iter()
                    .filter_map(|o| {
                        let r = o.readings.iter().find(|r| r.forcing == s.forcing)?;
                        match &r.kind {
                            ReadKind::NoStatement(why) => Some(describe_unread(why, &o.ctx)),
                            _ => None,
                        }
                    })
                    .collect();
                let first_reason = reasons.first().cloned().unwrap_or_default();
                let all_same = reasons.iter().all(|r| r == &first_reason);
                return Err(if all_same {
                    format!(
                        "--covariate {}={}: forcing `{}` needs no statement at any of the {} origins: \
                         {first_reason}. A statement is given only for a table whose rows after the origin \
                         at least one forecast depends on; drop it.",
                        s.forcing,
                        s.statement.as_str(),
                        s.forcing,
                        origins.len(),
                    )
                } else {
                    format!(
                        "--covariate {}={}: forcing `{}` needs no statement at any of the {} origins \
                         (e.g. at origin {}: {first_reason}). A statement is given only for a table whose \
                         rows after the origin at least one forecast depends on; drop it.",
                        s.forcing,
                        s.statement.as_str(),
                        s.forcing,
                        origins.len(),
                        first.label,
                    )
                });
            }
            if needed_count < origins.len() {
                notes.push(format!(
                    "--covariate {}={} applies to {needed_count} of {} origins (at the other {}, no row \
                     after the origin is read)",
                    s.forcing,
                    s.statement.as_str(),
                    origins.len(),
                    origins.len() - needed_count,
                ));
            }
        }

        let mut per_origin = Vec::with_capacity(origins.len());
        for o in origins {
            let specs_j: Vec<CovariateSpec> = specs
                .iter()
                .filter(|s| {
                    o.readings
                        .iter()
                        .find(|r| r.forcing == s.forcing)
                        .is_some_and(|r| !matches!(r.kind, ReadKind::NoStatement(_)))
                })
                .cloned()
                .collect();
            Self::resolve(&o.readings, &specs_j, &o.ctx)
                .map_err(|e| format!("origin {}: {e}", o.label))?;
            per_origin.push(specs_j);
        }
        Ok(ResolvedOriginCovariates { per_origin, notes })
    }
    /// The statements `specs` give for the forcings `readings` classify,
    /// checked: each names a forcing of the model, at most once, that the
    /// forecast reads after its origin, and `hold` names no cubic-spline
    /// table; and every such forcing has one. A forecast that breaks any of
    /// these is refused, with the message naming the forcing.
    pub(crate) fn resolve(readings: &[Reading], specs: &[CovariateSpec], ctx: &ReachContext) -> Result<Self, String> {
        let mut given: BTreeMap<&str, CovariateStatement> = BTreeMap::new();
        for s in specs {
            let Some(r) = readings.iter().find(|r| r.forcing == s.forcing) else {
                let names: Vec<&str> = readings.iter().map(|r| r.forcing.as_str()).collect();
                return Err(format!(
                    "--covariate {}={}: the model has no forcing `{}`{}.",
                    s.forcing,
                    s.statement.as_str(),
                    s.forcing,
                    if names.is_empty() {
                        "; it declares none".to_string()
                    } else {
                        format!("; its forcings are {}", names.join(", "))
                    }
                ));
            };
            if given.insert(s.forcing.as_str(), s.statement).is_some() {
                return Err(format!("--covariate names forcing `{}` twice; state it once.", s.forcing));
            }
            let no_statement = |why: String| {
                format!(
                    "--covariate {}={}: forcing `{}` needs no statement: {why}. A statement is given only \
                     for a table whose rows after the origin the forecast depends on; drop it.",
                    s.forcing,
                    s.statement.as_str(),
                    s.forcing,
                )
            };
            match &r.kind {
                ReadKind::NoStatement(why) => return Err(no_statement(describe_unread(why, ctx))),
                ReadKind::Table(t) if s.statement == CovariateStatement::Hold => {
                    if let Some(why) = hold_refusal(t, ctx) {
                        return Err(format!(
                            "--covariate {f}=hold: forcing `{f}` cannot be held: {why}. State \
                             --covariate {f}=prospective or --covariate {f}=realised.",
                            f = s.forcing
                        ));
                    }
                }
                ReadKind::Table(_) => {}
                ReadKind::Extrapolated(t) => match s.statement {
                    CovariateStatement::Hold => {
                        if let Some(why) = hold_refusal(t, ctx) {
                            return Err(format!(
                                "--covariate {f}=hold: forcing `{f}` cannot be held: {why}. Its table has no rows \
                                 after the origin, so the forecast has no values of it there but extrapolated ones; \
                                 extend the table past the origin.",
                                f = s.forcing
                            ));
                        }
                    }
                    CovariateStatement::Known(_) => {
                        return Err(format!(
                            "--covariate {f}={st}: the table of forcing `{f}` has no rows after the origin (its \
                             last is at {end}), so the forecast's values of it after the origin are its last \
                             row's, extrapolated, and no rows after the origin are {st}. State --covariate \
                             {f}=hold, which carries that value forward, or extend the table past the origin.",
                            f = s.forcing,
                            st = s.statement.as_str(),
                            end = ctx.at(t.end),
                        ));
                    }
                },
            }
        }
        let missing: Vec<String> = readings
            .iter()
            .filter_map(|r| match &r.kind {
                _ if given.contains_key(r.forcing.as_str()) => None,
                ReadKind::Table(t) => Some(refusal(&r.forcing, t, ctx)),
                ReadKind::Extrapolated(t) => Some(extrapolated_refusal(&r.forcing, t, ctx)),
                ReadKind::NoStatement(_) => None,
            })
            .collect();
        if !missing.is_empty() {
            return Err(missing.join("\nerror: "));
        }
        let stated = readings
            .iter()
            .filter_map(|r| match &r.kind {
                ReadKind::Table(t) | ReadKind::Extrapolated(t) => {
                    Some(Stated { forcing: r.forcing.clone(), statement: given[r.forcing.as_str()], table: t.clone() })
                }
                ReadKind::NoStatement(_) => None,
            })
            .collect();
        let notes = readings
            .iter()
            .filter_map(|r| match &r.kind {
                ReadKind::NoStatement(Unread::Piecewise { in_reach, last }) if !in_reach.is_empty() => {
                    Some(piecewise_note(&r.forcing, in_reach, *last, ctx))
                }
                _ => None,
            })
            .collect();
        Ok(Covariates { stated, notes })
    }

    /// The statements as the prediction's identity holds them, by forcing.
    /// Empty when the forecast reads no table forcing after its origin.
    pub(crate) fn key(&self) -> BTreeMap<String, CovariateStatement> {
        self.stated.iter().map(|s| (s.forcing.clone(), s.statement)).collect()
    }

    /// Hold each forcing stated `hold` in `compiled` at its value at the
    /// origin for every argument after the origin.
    pub(crate) fn apply_holds(&self, compiled: &mut sim::CompiledModel, origin: f64) -> Result<(), String> {
        for s in self.stated.iter().filter(|s| s.statement == CovariateStatement::Hold) {
            let value = compiled
                .hold_forcing_after(&s.forcing, origin)
                .map_err(|e| format!("holding forcing `{}` at the origin: {e}", s.forcing))?;
            if value.to_bits() != s.table.value_at_origin.to_bits() {
                return Err(format!(
                    "internal error: forcing `{}` is held at {value}, but the plan read its value at \
                     the origin as {}",
                    s.forcing, s.table.value_at_origin
                ));
            }
        }
        Ok(())
    }

    /// The `covariates` block of `forecast.json`; `None` when there is
    /// nothing to say, so a forecast that reads no table forcing after its
    /// origin writes no block.
    pub(crate) fn manifest(&self, origin: f64, point: impl Fn(f64) -> serde_json::Value) -> Option<serde_json::Value> {
        if self.stated.is_empty() && self.notes.is_empty() {
            return None;
        }
        let forcings: Vec<serde_json::Value> = self
            .stated
            .iter()
            .map(|s| {
                let mut f = serde_json::json!({
                    "forcing": s.forcing,
                    "statement": s.statement,
                    "method": s.table.method,
                    "table": {
                        "source": s.table.source,
                        "rows_sha256": s.table.rows_sha256,
                        "first": point(s.table.first),
                        "end": point(s.table.end),
                    },
                    "lag": s.table.lag.manifest(),
                    "rows_after_origin": s.table.after_origin.manifest(&point),
                });
                if !s.table.after_origin.rows(Phase::Fit).is_empty() {
                    f["parameters"] = serde_json::json!(
                        "the fit's parameters depend on rows of this table after the origin; no statement removes that"
                    );
                }
                match (s.statement, s.table.extrapolated()) {
                    (CovariateStatement::Hold, _) => {
                        // The hold is on the table's argument: the forcing is
                        // held for every model time t with t − lag after the
                        // origin.
                        f["held"] = serde_json::json!({
                            "after": point(origin),
                            "on": "the table's argument, t − lag",
                            "value": s.table.value_at_origin,
                        });
                    }
                    // Read as it is past its last row: the statement covers its
                    // rows, and the values there are the last row's.
                    (CovariateStatement::Known(_), Some((after, to))) => {
                        f["extrapolated"] = serde_json::json!({
                            "after": point(after),
                            "to": point(to),
                            "on": "the table's argument, t − lag",
                        });
                    }
                    (CovariateStatement::Known(_), None) => {}
                }
                f
            })
            .collect();
        Some(serde_json::json!({ "forcings": forcings, "notes": self.notes }))
    }

    /// One line per statement, for the command's stderr.
    pub(crate) fn describe(&self) -> Vec<String> {
        self.stated
            .iter()
            .map(|s| {
                let what = match s.statement {
                    CovariateStatement::Known(Availability::Prospective) => {
                        "read as it is: its values after the origin were fixed or assumed at the origin".to_string()
                    }
                    CovariateStatement::Known(Availability::Realised) => {
                        format!("read as it is: the forecast is {REALISED_COVARIATES}")
                    }
                    CovariateStatement::Hold => {
                        format!(
                            "held at {}, the table's value at the origin, wherever its argument t − lag is after the origin",
                            crate::quantile::fmt_value(s.table.value_at_origin)
                        )
                    }
                };
                let past_end = match (s.statement, s.table.extrapolated()) {
                    (CovariateStatement::Known(_), Some((after, to))) => format!(
                        "; its table ends at t = {}, and its values at arguments from there to t = {} are its last \
                         row's, extrapolated",
                        crate::quantile::fmt_time(after),
                        crate::quantile::fmt_time(to)
                    ),
                    _ => String::new(),
                };
                format!("forcing `{}` after the forecast origin: {what}{past_end}", s.forcing)
            })
            .chain(self.notes.iter().cloned())
            .collect()
    }
}

impl AfterOrigin {
    /// `rows_after_origin` of a forcing's `forecast.json` entry: per phase
    /// that depends on a row after the origin, the rows.
    fn manifest(&self, point: impl Fn(f64) -> serde_json::Value) -> serde_json::Value {
        let mut doc = serde_json::Map::new();
        for (phase, rows) in &self.0 {
            let entry = serde_json::json!({ "rows": rows.iter().map(|&t| point(t)).collect::<Vec<_>>() });
            let key = serde_json::to_value(phase).expect("a phase serializes");
            doc.insert(key.as_str().expect("a phase is a string").to_string(), entry);
        }
        serde_json::Value::Object(doc)
    }
}

/// Rows named by their times, as a message writes them: `its row at X` or
/// `its rows at X, Y`.
fn rows_named(rows: &[f64], ctx: &ReachContext) -> String {
    let at: Vec<String> = rows.iter().map(|&t| ctx.at(t)).collect();
    match at.len() {
        1 => format!("its row at {}", at[0]),
        _ => format!("its rows at {}", at.join(", ")),
    }
}

/// The refusal of a forecast that depends on rows of the table of `forcing`
/// after its origin with no statement. The headline says where the table is
/// read: after the origin, when the forward simulation's last argument
/// `t − lag` is after it; before it otherwise, the forward simulation reading
/// only arguments before the origin, or only the filter before the origin or
/// the fit depending on such a row.
fn refusal(forcing: &str, t: &TableRead, ctx: &ReachContext) -> String {
    let source = t.source.as_ref().map(|s| format!(" `{s}`")).unwrap_or_default();
    let forward = t.after_origin.rows(Phase::Forward);
    let conditioning = t.after_origin.rows(Phase::Conditioning);
    let fit = t.after_origin.rows(Phase::Fit);
    let last_argument = t.lag.last_argument(ctx.reach_end);
    let depend = |rows: &[f64]| match t.method {
        _ if rows.first() == Some(&t.first) && t.method != TableMethod::Spline => {
            format!("its first row's value, at {}, which the table holds before it", ctx.at(t.first))
        }
        TableMethod::Linear => format!("values interpolated toward {}, after the origin", rows_named(rows, ctx)),
        TableMethod::Constant => format!("{}, after the origin", rows_named(rows, ctx)),
        TableMethod::Spline => format!("a cubic spline whose every value depends on {}, after the origin", rows_named(rows, ctx)),
    };
    let mut msg = if last_argument > ctx.origin + TIME_TIE_EPS {
        format!(
            "forcing `{forcing}` is read after the forecast origin and nothing says how.\n  \
             origin {}, reach {} (to {}); its table{source} has rows to {}.\n",
            ctx.at(ctx.origin),
            ctx.span(ctx.reach_end - ctx.origin),
            ctx.at(ctx.reach_end),
            ctx.at(t.end),
        )
    } else {
        let mut m = format!(
            "forcing `{forcing}` is read before the forecast origin in a way that depends on its rows after \
             it, and nothing says how.\n  origin {}, reach {} (to {}); its table{source} has rows to {}.\n",
            ctx.at(ctx.origin),
            ctx.span(ctx.reach_end - ctx.origin),
            ctx.at(ctx.reach_end),
            ctx.at(t.end),
        );
        if !forward.is_empty() {
            m += &format!(
                "  The forecast reads its table at t − lag only up to {}, before the origin, and reads there {}.\n",
                ctx.at(last_argument),
                depend(forward)
            );
        } else if !conditioning.is_empty() {
            m += &format!("  The filter before the origin reads {}.\n", depend(conditioning));
        } else {
            m += "  The forecast's own computations depend on no row of its table after the origin.\n";
        }
        m
    };
    if !fit.is_empty() {
        msg += &format!("  The fit's parameters depend on {} as well; no statement removes that.\n", rows_named(fit, ctx));
    }
    match t.lag {
        _ if last_argument <= ctx.origin + TIME_TIE_EPS && !t.lag.is_parameter() => {}
        LagBound::None => {}
        LagBound::Constant(l) => msg += &format!(
            "  It has a lag of {}, so the forecast reads its table at t − lag, after the origin up to {}.\n",
            ctx.span(l),
            ctx.at(ctx.reach_end - l)
        ),
        LagBound::Draws { min, max } => msg += &format!(
            "  Its lag is a parameter, from {} to {} over the draws, so the forecast reads its table up to {}.\n",
            ctx.span(min),
            ctx.span(max),
            ctx.at(ctx.reach_end - min)
        ),
        LagBound::AtLeastZero => msg += "  Its lag is a parameter, judged at 0, so the forecast reads its table up \
                                         to the end of the reach.\n",
    }
    let hold = hold_refusal(t, ctx);
    let mut options = vec![
        ("prospective", "the values after the origin were fixed or assumed at the origin"),
        ("realised", "they were observed after the origin"),
    ];
    if hold.is_none() {
        options.push(("hold", "carry the value at the origin forward"));
    }
    let width = options.iter().map(|(s, _)| s.len()).max().unwrap_or(0);
    msg += "  State one of:";
    for (s, what) in &options {
        msg += &format!("\n    --covariate {forcing}={s:<width$}   {what}");
    }
    if let Some(why) = hold {
        msg += &format!("\n  (`hold` is not offered: {why}.)");
    }
    msg
}

/// The refusal of a forecast that reads the table of `forcing` past its last
/// row, at or before the origin, with no statement: the values it reads after
/// the origin are that row's, extrapolated, and `hold` is the statement that
/// says so.
fn extrapolated_refusal(forcing: &str, t: &TableRead, ctx: &ReachContext) -> String {
    let source = t.source.as_ref().map(|s| format!(" `{s}`")).unwrap_or_default();
    let mut msg = format!(
        "forcing `{forcing}` is read after the forecast origin, past the end of its table, and nothing says \
         how.\n  origin {}, reach {} (to {}); its table{source} has rows to {}, at or before the origin, so its \
         values after the origin are its last row's, extrapolated.\n",
        ctx.at(ctx.origin),
        ctx.span(ctx.reach_end - ctx.origin),
        ctx.at(ctx.reach_end),
        ctx.at(t.end),
    );
    match hold_refusal(t, ctx) {
        None => msg += &format!(
            "  State --covariate {forcing}=hold, which carries the value at the origin (its last row's) forward, \
             or extend the table past the origin."
        ),
        Some(why) => msg += &format!("  It cannot be held: {why}. Extend the table past the origin."),
    }
    msg
}

/// Why a table forcing cannot be held at the origin, if it cannot: a hold
/// must leave every value at and before the origin, in model time, as it is.
///
/// `hold` changes only the values at arguments after the origin, so it is
/// offered only where nothing else the forecast computes depends on a row
/// after the origin: not the fit, not the filter before the origin, and not
/// the value at the origin it carries forward. A forecast whose simulation
/// reads arguments at or before the origin reads them unheld, and those
/// depend on a later row only when the value at the origin does.
fn hold_refusal(t: &TableRead, ctx: &ReachContext) -> Option<String> {
    let after = |rows: &[f64]| -> Vec<f64> { rows.iter().copied().filter(|&x| x > ctx.origin + TIME_TIE_EPS).collect() };
    if t.method == TableMethod::Spline {
        return Some(
            "it is a cubic spline through its table (method = spline), whose value at every time depends \
             on every row, so cutting the table at the origin would change the forcing before the origin too"
                .to_string(),
        );
    }
    if let Some(lag) = t.lag.refuses_hold() {
        return Some(format!(
            "{lag}, so model times at or before the origin read its table after the origin, and holding \
             the table from the origin would change the forcing before the origin"
        ));
    }
    let carried = after(&t.value_at_origin_rows);
    if !carried.is_empty() {
        return Some(match t.method {
            _ if carried.first() == Some(&t.first) => format!(
                "its value at the origin, which hold carries forward, is its first row's value, at {}, after \
                 the origin",
                ctx.at(t.first)
            ),
            _ => format!(
                "its value at the origin, which hold carries forward, is interpolated toward {}, after the origin",
                rows_named(&carried, ctx)
            ),
        });
    }
    let conditioning = t.after_origin.rows(Phase::Conditioning);
    if !conditioning.is_empty() {
        return Some(format!(
            "the filter before the origin depends on {}, after the origin, and hold changes only values after \
             it",
            rows_named(conditioning, ctx)
        ));
    }
    let fit = t.after_origin.rows(Phase::Fit);
    (!fit.is_empty()).then(|| {
        format!(
            "the fit's parameters depend on {}, after the origin, and hold changes only the forecast's values \
             after it",
            rows_named(fit, ctx)
        )
    })
}

fn describe_unread(why: &Unread, ctx: &ReachContext) -> String {
    match why {
        Unread::DefinedForAllTime { kind } => format!("it is a {kind} forcing, defined by the model for all time"),
        Unread::Piecewise { .. } => "it is a piecewise forcing, whose values the model declares, and \
                                     which holds its last value after its last breakpoint"
            .to_string(),
        Unread::Window => "it is a bspline, a curve with coefficients rather than a table; past its \
                           window it is refused as forcing-outside-range"
            .to_string(),
        Unread::TableEndsByOrigin { end } => format!(
            "its table ends at {}, at or before the origin, and the forecast reads it at no argument \
             t − lag after the origin",
            ctx.at(*end)
        ),
        Unread::WithinLag { lag } => match *lag {
            LagBound::Draws { min, max } => format!(
                "its lag is a parameter, from {} to {} over the draws, at least the reach, so the forecast \
                 reads its table only up to the origin",
                ctx.span(min),
                ctx.span(max)
            ),
            other => format!(
                "its lag, {}, is at least the reach, so the forecast reads its table only up to the origin",
                ctx.span(other.range().0)
            ),
        },
        Unread::NoStepInReach { next } => format!(
            "it is read as a step (method = constant), and its first row after the origin, at {}, is \
             past the reach, so the forecast reads only its value at the origin",
            ctx.at(*next)
        ),
        Unread::InitOnly => {
            "it is read only in `init {}` (at the start of the run), never after the forecast origin".to_string()
        }
    }
}

/// The note on a piecewise forcing whose breakpoints the forecast passes.
fn piecewise_note(forcing: &str, in_reach: &[f64], last: Option<f64>, ctx: &ReachContext) -> String {
    let at: Vec<String> = in_reach.iter().map(|&b| ctx.at(b)).collect();
    let holds = match (last, in_reach.last()) {
        (Some(l), Some(&b)) if l == b => ", and holds its last value from the last of them on",
        _ => "",
    };
    format!(
        "forcing `{forcing}` is piecewise and changes at {} after the forecast origin, within the \
         reach, as the model declares{holds}",
        at.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ir::expr::Expr;
    use ir::time_func::{InterpMethod, Interpolated, Periodic, Piecewise, Sinusoidal, TimeFuncKind, TimeFunction};

    fn forcing(name: &str, kind: TimeFuncKind, lag: Option<f64>) -> TimeFunction {
        TimeFunction { name: name.into(), kind, dim: (0, 0), lag: lag.map(Expr::const_), data_source: None }
    }

    /// A table through the rows (0, 1), (20, 2), (40, 3), (60, 4), (100, 5).
    fn table(method: InterpMethod) -> TimeFuncKind {
        let t = [0.0, 20.0, 40.0, 60.0, 100.0].map(Expr::const_).to_vec();
        let v = [1.0, 2.0, 3.0, 4.0, 5.0].map(Expr::const_).to_vec();
        TimeFuncKind::Interpolated(Interpolated::knots(t, v, method))
    }

    /// The SIR golden with `forcings` declared, compiled.
    fn model(forcings: Vec<TimeFunction>) -> (ir::Model, sim::CompiledModel) {
        let path = format!("{}/../../../ocaml/golden/sir_basic.ir.json", env!("CARGO_MANIFEST_DIR"));
        let (mut m, _) = crate::util::load_ir(&path).unwrap();
        for p in &mut m.parameters {
            p.value = p.value.with_value(0.5);
        }
        m.time_functions.extend(forcings);
        let compiled = sim::CompiledModel::new(m.clone()).unwrap();
        (m, compiled)
    }

    /// The readings of a forecast whose every parameter lag is 0 at some
    /// draw.
    fn readings(forcings: Vec<TimeFunction>, origin: f64, reach_end: f64) -> Vec<Reading> {
        readings_at(forcings, origin, reach_end, (0.0, 20.0))
    }

    /// The readings of a forecast from the end of its training rows at
    /// `origin`, the run starting at day 0, whose every parameter lag ranges
    /// over `lags` across its draws.
    fn readings_at(forcings: Vec<TimeFunction>, origin: f64, reach_end: f64, lags: (f64, f64)) -> Vec<Reading> {
        readings_over(forcings, ForecastSpan { t_start: 0.0, extent: origin, origin, reach_end }, lags)
    }

    fn readings_over(forcings: Vec<TimeFunction>, span: ForecastSpan, lags: (f64, f64)) -> Vec<Reading> {
        let (m, c) = model(forcings);
        let draws = parameter_lags(&m, lags);
        classify(&m, &c, span, &draws)
    }

    /// `lags` for every forcing of `m` whose lag is not a constant.
    fn parameter_lags(m: &ir::Model, lags: (f64, f64)) -> BTreeMap<String, (f64, f64)> {
        m.time_functions
            .iter()
            .filter(|f| f.lag.as_ref().is_some_and(|l| !matches!(l, Expr::Const(_))))
            .map(|f| (f.name.clone(), lags))
            .collect()
    }

    fn kind_of<'a>(r: &'a [Reading], name: &str) -> &'a ReadKind {
        &r.iter().find(|r| r.forcing == name).unwrap().kind
    }

    fn ctx(calendar: &ir::caltime::CalendarAxis, origin: f64, h: f64) -> ReachContext<'_> {
        ReachContext { origin, reach_end: origin + h, calendar }
    }

    fn spec(s: &str) -> CovariateSpec {
        s.parse().unwrap()
    }

    /// A forecast from day 20, a row of the table, reaching 2 weeks reads a
    /// table with rows to day 100 after its origin, and is refused with no
    /// statement. The message names the forcing, the origin, the reach and
    /// the table's last row, as calendar dates when the model has an origin
    /// and as model time otherwise, and the three statements.
    #[test]
    fn a_table_read_after_the_origin_is_refused_with_its_dates() {
        let r = readings(vec![forcing("pop", table(InterpMethod::Linear), None)], 20.0, 34.0);
        assert!(matches!(kind_of(&r, "pop"), ReadKind::Table(_)));
        let dated = ir::caltime::CalendarAxis::parse("days", Some("2020-01-01")).unwrap();
        let err = Covariates::resolve(&r, &[], &ctx(&dated, 20.0, 14.0)).unwrap_err();
        for want in [
            "forcing `pop` is read after the forecast origin and nothing says how.",
            "origin 2020-01-21, reach 14 days (to 2020-02-04); its table has rows to 2020-04-10.",
            "--covariate pop=prospective   the values after the origin were fixed or assumed at the origin",
            "--covariate pop=realised      they were observed after the origin",
            "--covariate pop=hold          carry the value at the origin forward",
        ] {
            assert!(err.contains(want), "missing {want:?} in:\n{err}");
        }
        let undated = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let err = Covariates::resolve(&r, &[], &ctx(&undated, 20.0, 14.0)).unwrap_err();
        assert!(err.contains("origin t = 20, reach 14 days (to t = 34); its table has rows to t = 100."), "{err}");
    }

    /// Each statement resolves; the key holds it, and `realised` alone makes
    /// the forecast conditional on covariates observed after its origin, which
    /// its manifest block says.
    #[test]
    fn each_statement_resolves_and_realised_labels_the_forecast() {
        let r = readings(vec![forcing("pop", table(InterpMethod::Linear), None)], 20.0, 34.0);
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let point = |t: f64| serde_json::json!({ "t": t });
        for (s, statement) in [
            ("pop=prospective", CovariateStatement::Known(Availability::Prospective)),
            ("pop=realised", CovariateStatement::Known(Availability::Realised)),
            ("pop=hold", CovariateStatement::Hold),
        ] {
            let c = Covariates::resolve(&r, &[spec(s)], &ctx(&cal, 20.0, 14.0)).unwrap();
            assert_eq!(c.key(), BTreeMap::from([("pop".to_string(), statement)]));
            let block = c.manifest(20.0, point).unwrap();
            assert_eq!(block["forcings"][0]["statement"], statement.as_str());
            let realised = statement == CovariateStatement::Known(Availability::Realised);
            let key = serde_json::json!({ "covariates": c.key() });
            assert_eq!(crate::fit::input_labels::of_forecast(&key).contains(&REALISED_COVARIATES), realised, "{s}");
            assert!(block.get("label").is_none(), "the forecast's labels are top-level in forecast.json");
            assert_eq!(block["forcings"][0].get("held").is_some(), statement == CovariateStatement::Hold);
        }
    }

    /// A forcing with a lag of 10 days reads its table at t − 10, from an
    /// origin at day 24, through rows at 0, 20, 40, 60 and 100. A reach of 6
    /// days reads arguments up to day 20, a row before the origin, and needs
    /// no statement. A reach of 7 days reads arguments up to day 21, whose
    /// value is interpolated toward the day-40 row, after the origin, so it
    /// needs a statement although its last argument is before the origin; so
    /// does a reach of 14 days, which reads arguments after the origin.
    #[test]
    fn a_lagged_table_needs_a_statement_only_once_the_reach_exceeds_its_lag() {
        let lagged = || vec![forcing("pop", table(InterpMethod::Linear), Some(10.0))];
        let short = readings(lagged(), 24.0, 30.0);
        assert_eq!(kind_of(&short, "pop"), &ReadKind::NoStatement(Unread::WithinLag { lag: LagBound::Constant(10.0) }));
        let toward = readings(lagged(), 24.0, 31.0);
        assert!(matches!(kind_of(&toward, "pop"), ReadKind::Table(_)), "day 21 interpolates toward the day-40 row");
        let long = readings(lagged(), 24.0, 38.0);
        let ReadKind::Table(t) = kind_of(&long, "pop") else { panic!("a reach past the lag reads the table") };
        assert_eq!(t.lag, LagBound::Constant(10.0));
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let err = Covariates::resolve(&long, &[], &ctx(&cal, 24.0, 14.0)).unwrap_err();
        assert!(
            err.contains("It has a lag of 10 days, so the forecast reads its table at t − lag, after the origin up to t = 28."),
            "{err}"
        );
        let refused = Covariates::resolve(&short, &[spec("pop=hold")], &ctx(&cal, 24.0, 6.0)).unwrap_err();
        assert!(refused.contains("needs no statement") && refused.contains("lag"), "{refused}");
    }

    /// Periodic kinds and a piecewise forcing need no statement, and a
    /// statement for one is refused; a piecewise breakpoint within the reach
    /// is named in a note.
    #[test]
    fn periodic_and_piecewise_forcings_need_no_statement() {
        let c = Expr::const_;
        let r = readings(
            vec![
                forcing(
                    "season",
                    TimeFuncKind::Sinusoidal(Sinusoidal { amplitude: c(0.2), period: c(365.0), phase: c(0.0), baseline: c(1.0) }),
                    None,
                ),
                forcing("week", TimeFuncKind::Periodic(Periodic { period: c(7.0), values: vec![c(1.0), c(0.5)] }), None),
                forcing(
                    "lockdown",
                    TimeFuncKind::Piecewise(Piecewise { breakpoints: vec![c(10.0), c(30.0)], values: vec![c(1.0), c(0.4), c(0.8)] }),
                    None,
                ),
            ],
            24.0,
            38.0,
        );
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let resolved = Covariates::resolve(&r, &[], &ctx(&cal, 24.0, 14.0)).unwrap();
        assert!(resolved.key().is_empty(), "nothing needs a statement");
        assert_eq!(resolved.notes.len(), 1, "{:?}", resolved.notes);
        assert!(
            resolved.notes[0].contains("`lockdown`") && resolved.notes[0].contains("t = 30") && !resolved.notes[0].contains("t = 10"),
            "the note names the breakpoint the reach passes: {}",
            resolved.notes[0]
        );
        for name in ["season", "week", "lockdown"] {
            let err =
                Covariates::resolve(&r, &[spec(&format!("{name}=realised"))], &ctx(&cal, 24.0, 14.0)).unwrap_err();
            assert!(err.contains(&format!("forcing `{name}` needs no statement")), "{err}");
        }
    }

    /// A table through (0, 1), (12, 2), (24, 3): its last row at day 24.
    fn ends(m: InterpMethod) -> TimeFuncKind {
        let t = [0.0, 12.0, 24.0].map(Expr::const_).to_vec();
        let v = [1.0, 2.0, 3.0].map(Expr::const_).to_vec();
        TimeFuncKind::Interpolated(Interpolated::knots(t, v, m))
    }

    /// A table whose last row is at or before the origin, read after the
    /// origin, gives values there only by extrapolating its last row: no
    /// statement is refused naming `hold`, `prospective` and `realised` are
    /// refused saying the table has no rows after the origin, and `hold`
    /// resolves, held at the last row's value and in the key. A cubic spline
    /// cannot be held, so its refusal says to extend the table.
    #[test]
    fn a_table_that_ends_by_the_origin_and_is_read_after_it_must_be_held() {
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        for origin in [24.0, 30.0] {
            let r = readings(vec![forcing("ended", ends(InterpMethod::Linear), None)], origin, origin + 14.0);
            let ReadKind::Extrapolated(t) = kind_of(&r, "ended") else { panic!("{:?}", kind_of(&r, "ended")) };
            assert_eq!(t.end, 24.0);
            let c = ctx(&cal, origin, 14.0);
            let err = Covariates::resolve(&r, &[], &c).unwrap_err();
            for want in ["forcing `ended` is read after the forecast origin, past the end of its table",
                         "its table has rows to t = 24", "State --covariate ended=hold"] {
                assert!(err.contains(want), "missing {want:?} in:\n{err}");
            }
            for st in ["prospective", "realised"] {
                let err = Covariates::resolve(&r, &[spec(&format!("ended={st}"))], &c).unwrap_err();
                assert!(
                    err.contains("has no rows after the origin (its last is at t = 24)")
                        && err.contains("State --covariate ended=hold")
                        && err.contains("extend the table"),
                    "{err}"
                );
            }
            let held = Covariates::resolve(&r, &[spec("ended=hold")], &c).unwrap();
            assert_eq!(held.key(), BTreeMap::from([("ended".to_string(), CovariateStatement::Hold)]));
            let block = held.manifest(origin, |t| serde_json::json!({ "t": t })).unwrap();
            assert_eq!(block["forcings"][0]["held"]["value"], serde_json::json!(3.0), "{block}");
            assert!(block["forcings"][0].get("extrapolated").is_none(), "{block}");
        }
        let r = readings(vec![forcing("spline", ends(InterpMethod::Spline), None)], 24.0, 38.0);
        assert!(matches!(kind_of(&r, "spline"), ReadKind::Extrapolated(_)));
        let c = ctx(&cal, 24.0, 14.0);
        let err = Covariates::resolve(&r, &[], &c).unwrap_err();
        assert!(err.contains("It cannot be held") && err.contains("Extend the table past the origin"), "{err}");
        let err = Covariates::resolve(&r, &[spec("spline=hold")], &c).unwrap_err();
        assert!(err.contains("cannot be held") && err.contains("extend the table past the origin"), "{err}");
    }

    /// A forecast from before a table's end that reads past it is stated by
    /// `prospective` or `realised`, which cover its rows; `forecast.json`
    /// records the span of arguments past the last row beside the statement,
    /// and the run's note says so. A reach within the table, and `hold`,
    /// record none.
    #[test]
    fn a_statement_records_the_span_read_past_the_tables_end() {
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let point = |t: f64| serde_json::json!({ "t": t });
        let r = readings(vec![forcing("pop", table(InterpMethod::Linear), None)], 60.0, 120.0);
        let c = ctx(&cal, 60.0, 60.0);
        let known = Covariates::resolve(&r, &[spec("pop=prospective")], &c).unwrap();
        let block = known.manifest(60.0, point).unwrap();
        assert_eq!(block["forcings"][0]["extrapolated"]["after"], point(100.0), "{block}");
        assert_eq!(block["forcings"][0]["extrapolated"]["to"], point(120.0), "{block}");
        let line = &known.describe()[0];
        assert!(line.contains("its table ends at t = 100") && line.contains("to t = 120") && line.contains("extrapolated"), "{line}");
        let held = Covariates::resolve(&r, &[spec("pop=hold")], &c).unwrap();
        assert!(held.manifest(60.0, point).unwrap()["forcings"][0].get("extrapolated").is_none());
        let within = readings(vec![forcing("pop", table(InterpMethod::Linear), None)], 20.0, 34.0);
        let c = ctx(&cal, 20.0, 14.0);
        let known = Covariates::resolve(&within, &[spec("pop=realised")], &c).unwrap();
        assert!(known.manifest(20.0, point).unwrap()["forcings"][0].get("extrapolated").is_none());
        assert!(!known.describe()[0].contains("extrapolated"));
    }

    /// A table whose last row is at the origin, read only at arguments up to
    /// the origin under a lag at least the reach, and a step table whose next
    /// row is past the reach, read no table value after the origin.
    #[test]
    fn a_table_read_only_up_to_the_origin_needs_no_statement() {
        let r = readings(
            vec![forcing("ended", ends(InterpMethod::Linear), Some(14.0)), forcing("step", table(InterpMethod::Constant), None)],
            24.0,
            38.0,
        );
        assert_eq!(kind_of(&r, "ended"), &ReadKind::NoStatement(Unread::TableEndsByOrigin { end: 24.0 }));
        assert_eq!(kind_of(&r, "step"), &ReadKind::NoStatement(Unread::NoStepInReach { next: 40.0 }));
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let err = Covariates::resolve(&r, &[spec("ended=hold")], &ctx(&cal, 24.0, 14.0)).unwrap_err();
        assert!(err.contains("forcing `ended` needs no statement") && err.contains("no argument"), "{err}");
        let r = readings(vec![forcing("step", table(InterpMethod::Constant), None)], 24.0, 44.0);
        assert!(matches!(kind_of(&r, "step"), ReadKind::Table(_)), "a reach past the next step reads it");
    }

    /// `hold` is refused for a cubic-spline table, which the refusal of a
    /// missing statement does not offer it for; an unknown forcing and a
    /// forcing stated twice are refused.
    #[test]
    fn hold_is_refused_for_a_spline_table_and_a_statement_names_one_forcing_once() {
        let r = readings(vec![forcing("pop", table(InterpMethod::Spline), None)], 24.0, 38.0);
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let c = ctx(&cal, 24.0, 14.0);
        let err = Covariates::resolve(&r, &[spec("pop=hold")], &c).unwrap_err();
        assert!(err.contains("--covariate pop=hold") && err.contains("cubic spline"), "{err}");
        let missing = Covariates::resolve(&r, &[], &c).unwrap_err();
        assert!(!missing.contains("--covariate pop=hold ") && missing.contains("`hold` is not offered"), "{missing}");
        assert!(Covariates::resolve(&r, &[spec("pop=realised")], &c).is_ok());
        let err = Covariates::resolve(&r, &[spec("births=realised")], &c).unwrap_err();
        assert!(err.contains("no forcing `births`") && err.contains("pop"), "{err}");
        let err = Covariates::resolve(&r, &[spec("pop=realised"), spec("pop=prospective")], &c).unwrap_err();
        assert!(err.contains("twice"), "{err}");
    }

    /// A spline table with a lag of 20 days and a reach of 14: the run's last
    /// argument stays before the origin, but a natural spline's value at every
    /// argument depends on every row, so its rows after the origin are read
    /// and it needs a statement; `hold` is not offered for it.
    #[test]
    fn a_spline_table_within_its_lag_still_needs_a_statement() {
        let r = readings(vec![forcing("pop", table(InterpMethod::Spline), Some(20.0))], 24.0, 38.0);
        let ReadKind::Table(t) = kind_of(&r, "pop") else { panic!("a spline with rows after the origin is read after it") };
        assert_eq!(t.lag, LagBound::Constant(20.0));
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let c = ctx(&cal, 24.0, 14.0);
        let err = Covariates::resolve(&r, &[], &c).unwrap_err();
        assert!(err.contains("forcing `pop` is read before the forecast origin in a way that depends on its rows after it") && err.contains("`hold` is not offered"), "{err}");
        assert!(Covariates::resolve(&r, &[spec("pop=hold")], &c).unwrap_err().contains("cubic spline"));
        assert!(Covariates::resolve(&r, &[spec("pop=prospective")], &c).is_ok());
    }

    /// A step table with rows at 0, 20, 40 and 63, from an origin at day 24
    /// with a reach of 14 days. With no lag its next row, day 40, is past the
    /// reach. A lag of −5 days (IR built directly; the compiler refuses one)
    /// reads arguments up to day 43, so it reads the day-40 row and needs a
    /// statement, and it cannot be held, since model times before the origin
    /// read the table after it. A lag that is a parameter, at least 0 at every
    /// draw, reads arguments up to day 38 and no row after the origin; over a
    /// reach of 20 days it reads up to day 44, needs a statement, and can be
    /// held.
    #[test]
    fn a_negative_or_parameter_lag_reads_rows_after_the_origin_and_only_the_negative_cannot_be_held() {
        let step = || {
            let t = [0.0, 20.0, 40.0, 63.0].map(Expr::const_).to_vec();
            let v = [1.0, 2.0, 3.0, 4.0].map(Expr::const_).to_vec();
            TimeFuncKind::Interpolated(Interpolated::knots(t, v, InterpMethod::Constant))
        };
        let none = readings(vec![forcing("pop", step(), None)], 24.0, 38.0);
        assert_eq!(kind_of(&none, "pop"), &ReadKind::NoStatement(Unread::NoStepInReach { next: 40.0 }));
        let negative = readings(vec![forcing("pop", step(), Some(-5.0))], 24.0, 38.0);
        let parameter = |reach_end: f64| {
            readings(vec![TimeFunction { lag: Some(Expr::param("gamma")), ..forcing("pop", step(), None) }], 24.0, reach_end)
        };
        assert_eq!(kind_of(&parameter(38.0), "pop"), &ReadKind::NoStatement(Unread::NoStepInReach { next: 40.0 }));
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let c = ctx(&cal, 24.0, 14.0);
        let ReadKind::Table(t) = kind_of(&negative, "pop") else { panic!("negative: the day-40 row is read") };
        assert_eq!(t.lag, LagBound::Constant(-5.0));
        assert!(Covariates::resolve(&negative, &[spec("pop=realised")], &c).is_ok());
        let err = Covariates::resolve(&negative, &[], &c).unwrap_err();
        assert!(err.contains("`hold` is not offered") && !err.contains("pop=hold "), "{err}");
        let err = Covariates::resolve(&negative, &[spec("pop=hold")], &c).unwrap_err();
        assert!(err.contains("cannot be held") && err.contains("negative") && err.contains("before the origin"), "{err}");
        let longer = parameter(44.0);
        let c = ctx(&cal, 24.0, 20.0);
        let ReadKind::Table(t) = kind_of(&longer, "pop") else { panic!("parameter: the day-40 row is read") };
        assert_eq!(t.lag, LagBound::Draws { min: 0.0, max: 20.0 });
        assert!(Covariates::resolve(&longer, &[spec("pop=realised")], &c).is_ok());
        let err = Covariates::resolve(&longer, &[], &c).unwrap_err();
        assert!(err.contains("pop=hold ") && !err.contains("`hold` is not offered") && !err.contains("negative"), "{err}");
        assert!(Covariates::resolve(&longer, &[spec("pop=hold")], &c).is_ok());
    }

    /// The refusal's statements line up in one column whatever the forcing's
    /// name.
    #[test]
    fn the_refusals_statements_line_up() {
        let r = readings(vec![forcing("a_long_forcing_name_p0", table(InterpMethod::Linear), None)], 20.0, 34.0);
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let err = Covariates::resolve(&r, &[], &ctx(&cal, 20.0, 14.0)).unwrap_err();
        let columns: Vec<usize> = err
            .lines()
            .filter(|l| l.trim_start().starts_with("--covariate"))
            .map(|l| {
                // Where the explanation starts: the first word after the statement.
                let eq = l.find('=').unwrap();
                let gap = eq + l[eq..].find(' ').unwrap();
                gap + l[gap..].find(|c: char| c != ' ').unwrap()
            })
            .collect();
        assert_eq!(columns.len(), 3, "{err}");
        assert!(columns.iter().all(|&c| c == columns[0]), "{err}");
    }

    /// The rows after a cut at `cut` that each forcing's values before it
    /// depend on, for a run from day 0, a parameter lag judged at 0 as a fit
    /// judges it.
    fn dependence(forcings: Vec<TimeFunction>, cut: f64) -> Vec<(String, usize)> {
        dependence_at(forcings, cut, LagBound::AtLeastZero)
    }

    /// As [`dependence`], every parameter lag judged at `bound`: for
    /// `AtLeastZero` the fit's judgement, and for a range over draws the
    /// forecast's conditioning phase from an origin at the cut.
    fn dependence_at(forcings: Vec<TimeFunction>, cut: f64, bound: LagBound) -> Vec<(String, usize)> {
        let (m, c) = model(forcings.clone());
        match bound {
            LagBound::Draws { min, max } => readings_over(forcings, ForecastSpan { t_start: 0.0, extent: 0.0, origin: cut, reach_end: cut }, (min, max))
                .into_iter()
                .filter_map(|r| match r.kind {
                    ReadKind::Table(t) if !t.after_origin.rows(Phase::Conditioning).is_empty() => {
                        Some((r.forcing, t.after_origin.rows(Phase::Conditioning).len()))
                    }
                    _ => None,
                })
                .collect(),
            _ => fit_dependence(&m, &c, cut, 0.0).into_iter().map(|d| (d.forcing, d.rows_after_cut)).collect(),
        }
    }

    /// A linear table with rows at 0, 20, 40, 60 and 100 and a lag that is a
    /// parameter. With every draw's lag 15 days, the run before a cut at day
    /// 50 reads arguments up to day 35, which interpolate between the rows at
    /// 20 and 40, both before the cut: no dependence, as for a constant lag of
    /// 15. With one draw at 5 days, the arguments reach day 45 and
    /// interpolate toward the day-60 row. A fit is judged at 0.
    #[test]
    fn a_parameter_lag_is_judged_at_the_draws_lags() {
        let parameter =
            || vec![TimeFunction { lag: Some(Expr::param("gamma")), ..forcing("pop", table(InterpMethod::Linear), None) }];
        assert_eq!(dependence_at(parameter(), 50.0, LagBound::Draws { min: 15.0, max: 15.0 }), vec![]);
        assert_eq!(dependence_at(parameter(), 50.0, LagBound::Draws { min: 5.0, max: 15.0 }), vec![("pop".to_string(), 1)]);
        assert_eq!(
            dependence_at(parameter(), 50.0, LagBound::AtLeastZero),
            vec![("pop".to_string(), 1)],
            "the fit phase is judged at 0"
        );
    }

    /// A step table with rows at 0, 20, 40 and 63, from an origin at day 24
    /// with a reach of 14 days, under a parameter lag of 15 days at every
    /// draw: the last argument read is day 23, before the origin, so the
    /// forecast reads no row after it and needs no statement, and a
    /// statement for it is refused.
    #[test]
    fn a_parameter_lag_within_the_reach_over_every_draw_needs_no_statement() {
        let step = || {
            let t = [0.0, 20.0, 40.0, 63.0].map(Expr::const_).to_vec();
            let v = [1.0, 2.0, 3.0, 4.0].map(Expr::const_).to_vec();
            TimeFuncKind::Interpolated(Interpolated::knots(t, v, InterpMethod::Constant))
        };
        let lagged = || vec![TimeFunction { lag: Some(Expr::param("gamma")), ..forcing("pop", step(), None) }];
        let r = readings_at(lagged(), 24.0, 38.0, (15.0, 15.0));
        assert_eq!(
            kind_of(&r, "pop"),
            &ReadKind::NoStatement(Unread::WithinLag { lag: LagBound::Draws { min: 15.0, max: 15.0 } })
        );
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let err = Covariates::resolve(&r, &[spec("pop=realised")], &ctx(&cal, 24.0, 14.0)).unwrap_err();
        assert!(err.contains("needs no statement") && err.contains("from 15 days to 15 days over the draws"), "{err}");
    }

    /// A cut at day 50 of the table with rows at 0, 20, 40, 60 and 100: a
    /// spline depends on both rows after it; a linear table, whose cut falls
    /// between the rows at 40 and 60, on the row at 60; a step table on
    /// none. A linear table cut at one of its rows, and one ending at the
    /// cut, depend on none.
    #[test]
    fn values_before_the_cut_depend_on_rows_after_it_for_splines_and_linear_tables_cut_between_rows() {
        assert_eq!(dependence(vec![forcing("pop", table(InterpMethod::Spline), None)], 50.0), vec![("pop".to_string(), 2)]);
        assert_eq!(dependence(vec![forcing("pop", table(InterpMethod::Linear), None)], 50.0), vec![("pop".to_string(), 1)]);
        assert_eq!(dependence(vec![forcing("pop", table(InterpMethod::Constant), None)], 50.0), vec![]);
        assert_eq!(dependence(vec![forcing("pop", table(InterpMethod::Linear), None)], 40.0), vec![], "a cut at a row");
        let ends = TimeFuncKind::Interpolated(Interpolated::knots(
            [0.0, 12.0, 24.0].map(Expr::const_).to_vec(),
            [1.0, 2.0, 3.0].map(Expr::const_).to_vec(),
            InterpMethod::Spline,
        ));
        assert_eq!(dependence(vec![forcing("pop", ends, None)], 24.0), vec![], "a table ending at the cut");
    }

    /// A lag shifts the arguments the run before the cut reads. A positive
    /// lag can keep them before the stretch the next row reaches into; a
    /// negative one (IR built directly) reads rows after the cut, even of a
    /// step table; a lag that is a parameter, at least 0, is judged as a lag
    /// of 0.
    #[test]
    fn a_lag_judges_the_dependence_on_the_tables_argument() {
        let linear = |lag| vec![forcing("pop", table(InterpMethod::Linear), lag)];
        assert_eq!(dependence(linear(Some(15.0)), 50.0), vec![], "arguments up to 35 read no row after 40");
        assert_eq!(dependence(linear(Some(5.0)), 50.0), vec![("pop".to_string(), 1)], "arguments up to 45 interpolate toward 60");
        assert_eq!(dependence(linear(Some(-5.0)), 50.0), vec![("pop".to_string(), 1)]);
        assert_eq!(dependence(linear(Some(-15.0)), 50.0), vec![("pop".to_string(), 2)], "the row at 60, and 100 beyond the argument 65");
        let step = |lag| vec![forcing("pop", table(InterpMethod::Constant), lag)];
        assert_eq!(dependence(step(Some(-15.0)), 50.0), vec![("pop".to_string(), 1)]);
        let parameter = |m| vec![TimeFunction { lag: Some(Expr::param("gamma")), ..forcing("pop", table(m), None) }];
        assert_eq!(dependence(parameter(InterpMethod::Constant), 50.0), vec![], "a step table reads no row after the cut");
        assert_eq!(dependence(parameter(InterpMethod::Linear), 50.0), vec![("pop".to_string(), 1)], "as with no lag");
        assert_eq!(dependence(parameter(InterpMethod::Spline), 50.0), vec![("pop".to_string(), 2)]);
    }

    /// A table whose first row, at day 60, is after a cut at day 50. Before its
    /// first row a table holds that row's value (under
    /// --allow-forcing-extrapolation), so a run from day 0 reads the day-60
    /// row's value at every time before the cut, for a linear and a step table
    /// alike.
    #[test]
    fn values_before_a_tables_first_row_depend_on_it() {
        let late = |m: InterpMethod| {
            TimeFuncKind::Interpolated(Interpolated::knots(
                [60.0, 100.0].map(Expr::const_).to_vec(),
                [4.0, 5.0].map(Expr::const_).to_vec(),
                m,
            ))
        };
        for m in [InterpMethod::Linear, InterpMethod::Constant] {
            assert_eq!(dependence(vec![forcing("pop", late(m.clone()), None)], 50.0), vec![("pop".to_string(), 1)], "{m:?}");
        }
    }

    /// The rows each method's values over a window of arguments depend on,
    /// through rows at 0, 20, 40, 60 and 100.
    #[test]
    fn rows_read_follows_each_method() {
        let times = [0.0, 20.0, 40.0, 60.0, 100.0];
        let w = |lo, hi| ArgumentWindow { lo, hi };
        use TableMethod::{Constant, Linear, Spline};
        assert_eq!(rows_read(Linear, &times, w(0.0, 50.0)), vec![0.0, 20.0, 40.0, 60.0], "50 interpolates toward 60");
        assert_eq!(rows_read(Linear, &times, w(25.0, 40.0)), vec![20.0, 40.0], "an end at a row reads that row");
        assert_eq!(rows_read(Linear, &times, w(25.0, 30.0)), vec![20.0, 40.0], "within one stretch, its two rows");
        assert_eq!(rows_read(Linear, &times, w(-10.0, -5.0)), vec![0.0], "before the first row, the first row");
        assert_eq!(rows_read(Linear, &times, w(110.0, 120.0)), vec![100.0], "after the last row, the last row");
        assert_eq!(rows_read(Constant, &times, w(25.0, 50.0)), vec![20.0, 40.0], "a step reads back, not ahead");
        assert_eq!(rows_read(Constant, &times, w(-5.0, 10.0)), vec![0.0]);
        assert_eq!(rows_read(Spline, &times, w(25.0, 26.0)), times.to_vec());
        assert_eq!(rows_read(Linear, &times, w(30.0, 20.0)), Vec::<f64>::new(), "an empty window reads nothing");
        assert_eq!(rows_read(Linear, &times, w(40.0 + TIME_TIE_EPS / 2.0, 40.0 + TIME_TIE_EPS / 2.0)), vec![40.0], "within the tie of a row");
    }

    /// A linear table with rows at 0, 20, 40, 60 and 100, a forecast from day
    /// 30 to day 38 after training rows ending at day 24: the fit (to day 24)
    /// and the filter (to day 30) each interpolate toward the day-40 row, and
    /// the simulation after the origin reads it; each phase's rows are
    /// recorded, with the line saying the parameters depend on them. From an
    /// origin at the row at 20, after training rows ending there, only the
    /// simulation after the origin depends on a later row.
    #[test]
    fn each_phases_rows_after_the_origin_are_recorded() {
        let linear = || vec![forcing("pop", table(InterpMethod::Linear), None)];
        let r = readings_over(linear(), ForecastSpan { t_start: 0.0, extent: 24.0, origin: 30.0, reach_end: 38.0 }, (0.0, 0.0));
        let ReadKind::Table(t) = kind_of(&r, "pop") else { panic!("the table is read") };
        for phase in [Phase::Fit, Phase::Conditioning, Phase::Forward] {
            assert_eq!(t.after_origin.rows(phase), [40.0], "{phase:?}");
        }
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let c = Covariates::resolve(&r, &[spec("pop=prospective")], &ctx(&cal, 30.0, 8.0)).unwrap();
        let block = c.manifest(30.0, |t| serde_json::json!({ "t": t })).unwrap();
        let pop = &block["forcings"][0];
        assert_eq!(pop["rows_after_origin"]["fit"]["rows"], serde_json::json!([{ "t": 40.0 }]), "{pop:#}");
        assert!(pop["parameters"].is_string(), "{pop:#}");
        assert!(block.get("interpolation").is_none());
        let at_row = readings_over(linear(), ForecastSpan { t_start: 0.0, extent: 20.0, origin: 20.0, reach_end: 28.0 }, (0.0, 0.0));
        let ReadKind::Table(t) = kind_of(&at_row, "pop") else { panic!("the table is read") };
        assert_eq!(t.after_origin.rows(Phase::Forward), [40.0]);
        assert!(t.after_origin.rows(Phase::Fit).is_empty() && t.after_origin.rows(Phase::Conditioning).is_empty());
        let block = Covariates::resolve(&at_row, &[spec("pop=prospective")], &ctx(&cal, 20.0, 8.0)).unwrap()
            .manifest(20.0, |t| serde_json::json!({ "t": t }))
            .unwrap();
        assert!(block["forcings"][0].get("parameters").is_none());
        assert_eq!(block["forcings"][0]["rows_after_origin"].as_object().unwrap().len(), 1, "only the forward phase");
    }

    /// A lag of 10 days over a reach of 7 days from day 24: the forecast
    /// reads the table only up to day 21, between the rows at 20 and 40, so
    /// it depends on the day-40 row after the origin while reading no
    /// argument after it, and the refusal says so.
    #[test]
    fn a_table_read_only_before_the_origin_names_where_it_depends_on_a_later_row() {
        let r = readings(vec![forcing("pop", table(InterpMethod::Linear), Some(10.0))], 24.0, 31.0);
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let err = Covariates::resolve(&r, &[], &ctx(&cal, 24.0, 7.0)).unwrap_err();
        for want in [
            "forcing `pop` is read before the forecast origin in a way that depends on its rows after it, and nothing says how.",
            "The forecast reads its table at t − lag only up to t = 21, before the origin, and reads there values interpolated toward its row at t = 40, after the origin.",
        ] {
            assert!(err.contains(want), "missing {want:?} in:\n{err}");
        }
        assert!(!err.contains("It has a lag"), "{err}");
    }

    /// A forecast from day 50, the end of the training rows, over 5 days, of
    /// a linear table with rows at 0, 20, 40, 60 and 100 read under a
    /// parameter lag, every phase judged at the draws' lags. At a lag of 15
    /// days at every draw the fit, the filter and the simulation read
    /// arguments only up to day 40, a row, and no statement is needed. With a
    /// draw at 5 days each reads toward the day-60 row, the fit as the
    /// others, and the refusal says the fit's parameters depend on it.
    #[test]
    fn the_fit_phase_is_judged_at_the_draws_lags() {
        let lagged =
            || vec![TimeFunction { lag: Some(Expr::param("gamma")), ..forcing("pop", table(InterpMethod::Linear), None) }];
        let r = readings_at(lagged(), 50.0, 55.0, (15.0, 15.0));
        assert!(matches!(kind_of(&r, "pop"), ReadKind::NoStatement(Unread::WithinLag { .. })), "{:?}", kind_of(&r, "pop"));
        let r = readings_at(lagged(), 50.0, 55.0, (5.0, 15.0));
        let ReadKind::Table(t) = kind_of(&r, "pop") else { panic!("a draw at 5 days reads the day-60 row") };
        for phase in [Phase::Fit, Phase::Conditioning, Phase::Forward] {
            assert_eq!(t.after_origin.rows(phase), [60.0], "{phase:?}");
        }
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let err = Covariates::resolve(&r, &[], &ctx(&cal, 50.0, 5.0)).unwrap_err();
        assert!(err.contains("The fit's parameters depend on its row at t = 60 as well; no statement removes that."), "{err}");
    }

    /// A linear table with rows at 0, 20, 40, 60 and 100, forecast from day
    /// 30: its value at the origin, which `hold` carries forward, is
    /// interpolated toward the day-40 row, after the origin, so `hold` is
    /// refused and not offered. From the row at day 40, after training rows
    /// ending there, nothing before the origin depends on a later row and
    /// `hold` is accepted. With the training rows ending at day 30 and the
    /// origin at the row at 40 (a later origin), the fit still depends on the
    /// day-40 row only through the origin itself, which is not after it, and
    /// `hold` is accepted.
    #[test]
    fn hold_is_refused_when_the_value_at_the_origin_depends_on_a_later_row() {
        let linear = || vec![forcing("pop", table(InterpMethod::Linear), None)];
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let between = readings(linear(), 30.0, 44.0);
        let c = ctx(&cal, 30.0, 14.0);
        let err = Covariates::resolve(&between, &[spec("pop=hold")], &c).unwrap_err();
        assert!(
            err.contains("--covariate pop=hold: forcing `pop` cannot be held: its value at the origin, which hold \
                          carries forward, is interpolated toward its row at t = 40, after the origin."),
            "{err}"
        );
        let missing = Covariates::resolve(&between, &[], &c).unwrap_err();
        assert!(missing.contains("`hold` is not offered") && !missing.contains("pop=hold "), "{missing}");
        let at_row = readings(linear(), 40.0, 54.0);
        assert!(Covariates::resolve(&at_row, &[spec("pop=hold")], &ctx(&cal, 40.0, 14.0)).is_ok());
        let later = readings_over(linear(), ForecastSpan { t_start: 0.0, extent: 30.0, origin: 40.0, reach_end: 54.0 }, (0.0, 0.0));
        assert!(Covariates::resolve(&later, &[spec("pop=hold")], &ctx(&cal, 40.0, 14.0)).is_ok());
    }

    /// Holding applies to the compiled model each forcing stated `hold`, at
    /// the value the plan read at the origin, and to no other.
    #[test]
    fn apply_holds_holds_only_the_forcings_stated_hold() {
        let forcings =
            || vec![forcing("pop", table(InterpMethod::Linear), None), forcing("births", table(InterpMethod::Constant), None)];
        let r = readings(forcings(), 40.0, 60.0);
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let c = Covariates::resolve(&r, &[spec("pop=hold"), spec("births=prospective")], &ctx(&cal, 40.0, 20.0)).unwrap();
        let (_, mut compiled) = model(forcings());
        c.apply_holds(&mut compiled, 40.0).unwrap();
        let held = |n: &str| compiled.time_func_cache[compiled.time_func_index[n]].held;
        assert_eq!(held("pop"), Some(sim::compiled_model::HeldAfter { from: 40.0, value: 3.0 }));
        assert_eq!(held("births"), None);
    }

    /// A single-row table forcing referenced only inside `init {}` (directly
    /// or through a `let` binding) is evaluated exclusively at `t_start`, so
    /// it needs no `--covariate` statement; passing `--covariate f=hold` is
    /// refused with a message naming `init {}`. A forcing referenced in both
    /// `init {}` and a transition rate still requires `--covariate`, and a
    /// cubic-spline forcing read only in `init {}` whose knots extend past the
    /// origin still requires `--covariate`.
    #[test]
    fn init_only_table_forcing_needs_no_covariate_unless_spline_depends_on_future() {
        let single_row = |method| {
            TimeFuncKind::Interpolated(Interpolated::knots(
                vec![Expr::const_(0.0)],
                vec![Expr::const_(1000.0)],
                method,
            ))
        };
        let tf_ref = |name: &str| {
            Expr::TimeFunc(ir::expr::TimeFuncWrap {
                time_func: ir::expr::TimeFuncRef { name: name.into() },
            })
        };

        // 1. Direct init-only single-row constant forcing and transitive `let`
        //    init-only linear forcing both classify as `Unread::InitOnly`.
        let (mut m, _) = model(vec![
            forcing("start_pre", single_row(InterpMethod::Constant), None),
            forcing("start_sch", single_row(InterpMethod::Linear), None),
            forcing("shared_pop", single_row(InterpMethod::Constant), None),
            forcing("spline_init", table(InterpMethod::Spline), None),
        ]);
        m.bindings.push(ir::model::Binding {
            name: "sch0".into(),
            expr: tf_ref("start_sch"),
        });
        m.initial_conditions.0.insert(
            "S".into(),
            ir::model::InitSpec::Deterministic(Expr::bin_op(
                ir::expr::BinOp::Add,
                tf_ref("start_pre"),
                Expr::BindingRef(ir::expr::BindingRefWrap { binding_ref: "sch0".into() }),
            )),
        );
        m.initial_conditions.0.insert(
            "R".into(),
            ir::model::InitSpec::Deterministic(Expr::bin_op(
                ir::expr::BinOp::Add,
                tf_ref("shared_pop"),
                tf_ref("spline_init"),
            )),
        );
        // `shared_pop` is also referenced in a transition rate -> NOT init-only.
        m.transitions[0].rate = Expr::bin_op(
            ir::expr::BinOp::Mul,
            m.transitions[0].rate.clone(),
            tf_ref("shared_pop"),
        );

        let compiled = sim::CompiledModel::new(m.clone()).unwrap();
        let span = ForecastSpan { t_start: 0.0, extent: 40.0, origin: 40.0, reach_end: 80.0 };
        let r = classify(&m, &compiled, span, &BTreeMap::new());

        assert_eq!(kind_of(&r, "start_pre"), &ReadKind::NoStatement(Unread::InitOnly));
        assert_eq!(kind_of(&r, "start_sch"), &ReadKind::NoStatement(Unread::InitOnly));
        assert!(matches!(kind_of(&r, "shared_pop"), ReadKind::Extrapolated(_)), "{:?}", kind_of(&r, "shared_pop"));
        assert!(matches!(kind_of(&r, "spline_init"), ReadKind::Table(_)), "{:?}", kind_of(&r, "spline_init"));

        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();
        let c = ctx(&cal, 40.0, 40.0);
        let ok = Covariates::resolve(&r, &[spec("shared_pop=hold"), spec("spline_init=realised")], &c).unwrap();
        assert_eq!(ok.key().len(), 2);

        let err = Covariates::resolve(
            &r,
            &[spec("start_pre=hold"), spec("shared_pop=hold"), spec("spline_init=realised")],
            &c,
        )
        .unwrap_err();
        assert!(err.contains("init {}") && err.contains("start_pre"), "{err}");
    }

    #[test]
    fn resolve_origins_accepts_step_forcing_read_at_some_origins_and_omits_it_where_unread() {
        // Step forcing jumps every 120 days (t = 0, 120, 240); horizon is 91 days.
        // At origin t = 14 (reach 105), next jump at 120 is past the reach (`NoStepInReach`).
        // At origin t = 56 (reach 147), the jump at 120 falls inside the reach (`Table`).
        // Also include an init-only forcing to confirm unused forcings are still refused.
        let (mut m, _) = model(vec![
            forcing(
                "intake",
                TimeFuncKind::Interpolated(Interpolated::knots(
                    [0.0, 120.0, 240.0].map(Expr::const_).to_vec(),
                    [10.0, 20.0, 15.0].map(Expr::const_).to_vec(),
                    InterpMethod::Constant,
                )),
                None,
            ),
            forcing(
                "start_pop",
                TimeFuncKind::Interpolated(Interpolated::knots(
                    vec![Expr::const_(0.0)],
                    vec![Expr::const_(5000.0)],
                    InterpMethod::Constant,
                )),
                None,
            ),
        ]);
        m.initial_conditions.0.insert(
            "S".into(),
            ir::model::InitSpec::Deterministic(ir::expr::Expr::TimeFunc(ir::expr::TimeFuncWrap {
                time_func: ir::expr::TimeFuncRef { name: "start_pop".into() },
            })),
        );
        m.transitions[0].rate = ir::expr::Expr::bin_op(
            ir::expr::BinOp::Mul,
            m.transitions[0].rate.clone(),
            ir::expr::Expr::TimeFunc(ir::expr::TimeFuncWrap {
                time_func: ir::expr::TimeFuncRef { name: "intake".into() },
            }),
        );
        let compiled = sim::CompiledModel::new(m.clone()).unwrap();
        let cal = ir::caltime::CalendarAxis::parse("days", None).unwrap();

        let mk = |label: &'static str, origin: f64| {
            let span = ForecastSpan { t_start: 0.0, extent: origin, origin, reach_end: origin + 91.0 };
            OriginReadings {
                label,
                readings: classify(&m, &compiled, span, &BTreeMap::new()),
                ctx: ctx(&cal, origin, 91.0),
            }
        };

        // 1. Mixed origins: t = 14 does not cross t = 120, t = 56 does.
        let mixed = vec![mk("14", 14.0), mk("56", 56.0)];
        assert!(matches!(kind_of(&mixed[0].readings, "intake"), ReadKind::NoStatement(Unread::NoStepInReach { .. })));
        assert!(matches!(kind_of(&mixed[1].readings, "intake"), ReadKind::Table(_)));

        let resolved = Covariates::resolve_origins(&mixed, &[spec("intake=realised")]).unwrap();
        assert!(resolved.per_origin[0].is_empty(), "origin 14 should omit intake: {:?}", resolved.per_origin[0]);
        assert_eq!(resolved.per_origin[1], vec![spec("intake=realised")]);
        assert_eq!(resolved.notes.len(), 1);
        assert!(resolved.notes[0].contains("1 of 2 origins"), "{}", resolved.notes[0]);

        // 2. Omitting `--covariate intake=...` still fails naming origin 56.
        let missing = Covariates::resolve_origins(&mixed, &[]).unwrap_err();
        assert!(missing.contains("origin 56") && missing.contains("intake"), "{missing}");

        // 3. Init-only forcing is still refused across multi-origin calls.
        let init_err =
            Covariates::resolve_origins(&mixed, &[spec("intake=realised"), spec("start_pop=hold")]).unwrap_err();
        assert!(init_err.contains("start_pop") && init_err.contains("any of the 2 origins"), "{init_err}");

        // 4. Unknown and duplicate forcings are refused.
        let unk = Covariates::resolve_origins(&mixed, &[spec("intake=realised"), spec("bogus=hold")]).unwrap_err();
        assert!(unk.contains("no forcing `bogus`"), "{unk}");
        let dup = Covariates::resolve_origins(&mixed, &[spec("intake=realised"), spec("intake=hold")]).unwrap_err();
        assert!(dup.contains("twice"), "{dup}");

        // 5. Two origins where NEITHER crosses a step: refused cleanly.
        let both_unread = vec![mk("7", 7.0), mk("14", 14.0)];
        let none_err = Covariates::resolve_origins(&both_unread, &[spec("intake=realised")]).unwrap_err();
        assert!(none_err.contains("intake") && none_err.contains("any of the 2 origins"), "{none_err}");

        // 6. Single-origin `--origins 14` still refuses `--covariate intake=realised`.
        let single_unread = vec![mk("14", 14.0)];
        let single_err = Covariates::resolve_origins(&single_unread, &[spec("intake=realised")]).unwrap_err();
        assert!(single_err.contains("origin 14") && single_err.contains("intake"), "{single_err}");

        // 7. Extrapolated late origin (past last row at 240) still refuses `realised`.
        let with_extrap = vec![mk("56", 56.0), mk("245", 245.0)];
        let extrap_err = Covariates::resolve_origins(&with_extrap, &[spec("intake=realised")]).unwrap_err();
        assert!(extrap_err.contains("origin 245") && extrap_err.contains("no rows after the origin"), "{extrap_err}");
        // Holding across both works because t = 56 has a constant step table and t = 245 is extrapolated.
        let hold_ok = Covariates::resolve_origins(&with_extrap, &[spec("intake=hold")]).unwrap();
        assert_eq!(hold_ok.per_origin[0], vec![spec("intake=hold")]);
        assert_eq!(hold_ok.per_origin[1], vec![spec("intake=hold")]);
        assert!(hold_ok.notes.is_empty());
    }
}
