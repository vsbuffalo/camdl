use std::collections::HashSet;
use thiserror::Error;
use crate::{
    expr::Expr,
    model::{CompartmentKind, Model},
    quantity::{QuantityBody, QuantitySource, TemporalReduce, TimeReduce, ValueReduce},
};

#[derive(Debug, Error)]
pub enum ValidationError {
    #[error("duplicate compartment name: {0}")]
    DuplicateCompartment(String),

    #[error("duplicate transition name: {0}")]
    DuplicateTransition(String),

    #[error("duplicate parameter name: {0}")]
    DuplicateParameter(String),

    #[error("duplicate noise driver name: {0}")]
    DuplicateNoiseDriver(String),

    #[error("transition '{transition}' references unknown noise driver '{driver}'")]
    UnknownNoiseDriver { transition: String, driver: String },

    /// E526 in the OCaml validator. Malformed `joint_gamma` noise process
    /// (axis/output mismatch, invalid consumers, disallowed dependencies,
    /// external allocation table mismatch, etc.).
    #[error("noise process '{process}' {reason}")]
    MalformedNoiseProcess { process: String, reason: String },

    #[error("transition '{transition}' stoichiometry references unknown compartment '{compartment}'")]
    UnknownCompartmentInStoichiometry { transition: String, compartment: String },

    #[error("transition '{transition}' stoichiometry entry has zero delta for '{compartment}'")]
    ZeroDeltaInStoichiometry { transition: String, compartment: String },

    #[error("transition '{transition}' stoichiometry references real compartment '{compartment}'; real compartments cannot appear in stoichiometry")]
    RealCompartmentInStoichiometry { transition: String, compartment: String },

    #[error("real compartment '{0}' has no ODE equation")]
    MissingOdeEquation(String),

    #[error("ODE equation targets '{0}' which is not a real compartment")]
    OdeForNonRealCompartment(String),

    #[error("expression references unknown parameter '{0}'")]
    UnknownParameter(String),

    /// E518: a `const_ref` names no entry of `Model.constants`.
    #[error("expression references unknown constant '{0}'")]
    UnknownConstant(String),

    /// A model constant shares its name with a parameter (or another constant):
    /// the two would be one name with two meanings. The compiler refuses the
    /// source form as E278; this is the IR backstop.
    #[error("constant '{0}' is declared twice, or shares its name with a parameter")]
    DuplicateConstant(String),

    #[error("expression references unknown compartment '{0}'")]
    UnknownCompartment(String),

    #[error("expression references unknown table '{0}'")]
    UnknownTable(String),

    #[error("expression references unknown time function '{0}'")]
    UnknownTimeFunction(String),

    /// `forcing_basis` is a derivative node the compiler writes only inside a
    /// gradient map.
    #[error("forcing_basis({forcing}, {index}) appears outside a gradient map; only the compiler's derivative entries may hold it")]
    ForcingBasisOutsideGradient { forcing: String, index: u32 },

    /// A `forcing_basis` naming no spline forcing, or a basis index past its
    /// basis count.
    #[error("forcing_basis({forcing}, {index}) names {reason}")]
    ForcingBasisBadTarget { forcing: String, index: u32, reason: String },

    #[error("observation '{obs}' cumulative_flow references unknown transition '{transition}'")]
    UnknownTransitionInObservation { obs: String, transition: String },

    /// A `cumulative_flow_sum` is a union of flows, so it must be
    /// disjoint — a repeated transition counts every event on it twice. The
    /// OCaml expander catches this at the lowering site with a source span
    /// (E342); this is the backstop for an IR that never passed through it.
    #[error("observation '{obs}' names flow '{transition}' twice in one flow union — \
             a union of flows must be disjoint, or every event on it is counted twice")]
    DuplicateFlowInObservation { obs: String, transition: String },

    /// E538 in the OCaml validator. Stream-local flow bindings invariants.
    #[error("observation '{obs}': malformed flow bindings — {reason}")]
    MalformedFlowBindings { obs: String, reason: String },

    #[error("intervention '{intervention}' action references unknown compartment '{compartment}'")]
    UnknownCompartmentInIntervention { intervention: String, compartment: String },

    /// E521 in the OCaml validator. A grouped transfer moves individuals out of
    /// the stages of one cell of a staged compartment: at least two pairs,
    /// each source cell once, all cells integer or all real.
    #[error("the grouped transfer of intervention '{intervention}' {reason}")]
    MalformedGroupedTransfer { intervention: String, reason: String },

    /// E522 in the OCaml validator. Table shape, axis-label, CSR offset,
    /// external scale/default/ignore, or lookup-target invariant violation.
    #[error("table '{table}' {reason}")]
    MalformedTable { table: String, reason: String },

    /// E523 in the OCaml validator. An `AtUnbound` schedule list entry targets
    /// a missing, non-list, non-instant, or out-of-range table cell.
    #[error("schedule of intervention '{intervention}' {reason}")]
    MalformedSchedule { intervention: String, reason: String },

    #[error("balance constraint targets unknown compartment '{0}'")]
    UnknownCompartmentInBalance(String),

    #[error("initial condition references unknown compartment '{0}'")]
    UnknownCompartmentInInitialConditions(String),

    #[error("table lookup of '{table}' has wrong arity: {got} indices but the IR table \
             is rank-1 (multi-dimensional tables are pre-flattened by the compiler to a \
             single linear index, so a lookup must carry exactly 1 index)")]
    TableLookupArity { table: String, got: usize },

    #[error("table lookup of '{table}' uses a constant index {index} that is out of range: \
             the table has {len} cell(s), so the valid index range is [0, {len}) \
             (the runtime floors a fractional index before this check). Fix the index \
             expression or widen the table to {at_least} cell(s)", at_least = *index + 1)]
    TableLookupConstantIndexOutOfRange { table: String, index: i64, len: usize },

    #[error("initial value for compartment '{compartment}' is not finite (got {value}); \
             initial conditions must be finite numbers")]
    InitialValueNotFinite { compartment: String, value: f64 },

    #[error("initial value for compartment '{compartment}' must be nonnegative (got {value}); \
             a compartment cannot start with a negative population")]
    InitialValueNegative { compartment: String, value: f64 },

    #[error("initial value for integer compartment '{compartment}' must be a whole number \
             (got {value}); a fractional value would be silently truncated. Round it to a \
             whole count, or declare the compartment real if fractional state is intended")]
    InitialValueNotInteger { compartment: String, value: f64 },

    /// E515 in the OCaml validator. An initial condition may read
    /// another compartment's initial value, so the entries are evaluated in
    /// dependency order; a cycle has no such order and no value to report.
    #[error("initial conditions reference each other in a cycle: {}. An initial \
             condition may read another compartment's initial value, but the \
             references must form a chain, not a loop. Break the cycle by writing \
             one of these entries in terms of parameters only",
            .0.iter().chain(.0.first()).cloned().collect::<Vec<_>>().join(" -> "))]
    InitialConditionCycle(Vec<String>),

    /// E344 in the OCaml frontend. `CompartmentKind` selects which laws an
    /// `init {}` entry may draw from — a count law seeds an integer
    /// compartment, a continuous law seeds a real one — so this pair is an
    /// illegal state that only a hand-written or drifted IR can reach.
    #[error("initial condition '{compartment}' is drawn from `{law}`, which seeds \
             {expected}; '{compartment}' is not one. A count law (poisson, binomial, \
             neg_binomial) seeds an integer compartment and a continuous law (normal) \
             seeds a real one")]
    InitLawKindMismatch { compartment: String, law: String, expected: &'static str },

    /// E345 in the OCaml frontend. The balance stage recomputes its target from
    /// the declared expression after every substep, so a draw placed there is
    /// overwritten before the first step is scored — the model would look
    /// stochastic and behave deterministically.
    #[error("initial condition '{0}' is drawn from a law, but '{0}' is the \
             `balance {{ }}` target: the balance expression overwrites it after every \
             substep, so the draw is discarded. Draw one of the other compartments \
             instead, or drop the `balance {{ }}` block and write the budget as an \
             init expression")]
    InitLawOnBalanceTarget(String),

    #[error("quantity '{quantity}' uses '{leaf}', which is only meaningful inside a \
             transition rate or a likelihood, not in a quantity (a quantity is read at \
             output cadence over a finished trajectory). Reachable directly or via a \
             referenced binding; remove it from the quantity (and any binding it reaches)")]
    QuantityForbiddenLeaf { quantity: String, leaf: String },

    #[error("simulation horizon is not a forward interval: t_start = {t_start}, \
             t_end = {t_end}. Both must be finite and t_end strictly greater than \
             t_start. A non-advancing or inverted horizon is not an empty run — it \
             produces a header-only output file at exit 0, which reads as a \
             successful simulation. Fix `simulate {{ from = … to = … }}` in the model \
             (or the scenario / `--to` override that set it)")]
    InvalidHorizon { t_start: f64, t_end: f64 },

    #[error("reparameterization '{name}': {reason}")]
    MalformedReparameterization { name: String, reason: String },
}

pub fn validate(model: &Model) -> Result<(), Vec<ValidationError>> {
    let mut errors = Vec::new();

    // ── Build name sets ───────────────────────────────────────────────────────

    let mut comp_names:  HashSet<&str> = HashSet::new();
    let mut real_comps:  HashSet<&str> = HashSet::new();
    let mut int_comps:   HashSet<&str> = HashSet::new();
    let mut param_names: HashSet<&str> = HashSet::new();
    let mut table_names: HashSet<&str> = HashSet::new();
    // Per-table linear length, known statically only for Inline
    // tables (External tables get their values at runtime). Used to range-check
    // a compile-time-constant lookup index. External tables are absent from the
    // map → no static range check (the runtime handles them).
    let mut table_lens:  std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut list_tables: HashSet<&str> = HashSet::new();
    let mut table_cell_counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut table_map: std::collections::HashMap<&str, &crate::table::Table> = std::collections::HashMap::new();
    let mut tf_names:    HashSet<&str> = HashSet::new();
    let mut tr_names:    HashSet<&str> = HashSet::new();

    for c in &model.compartments {
        if !comp_names.insert(c.name.as_str()) {
            errors.push(ValidationError::DuplicateCompartment(c.name.clone()));
        }
        match c.kind {
            CompartmentKind::Real    => { real_comps.insert(c.name.as_str()); }
            CompartmentKind::Integer => { int_comps.insert(c.name.as_str()); }
        }
    }

    for p in &model.parameters {
        if !param_names.insert(p.name.as_str()) {
            errors.push(ValidationError::DuplicateParameter(p.name.clone()));
        }
        // (A parameter with both a distribution and a hierarchical prior is
        // not representable: `PriorSpec` is a single slot.)
    }

    let strat_dims: Option<std::collections::HashMap<&str, &[String]>> =
        model.model_structure.as_ref().map(|ms| {
            ms.dimensions.iter().map(|d| (d.name.as_str(), d.values.as_slice())).collect()
        });

    for t in &model.tables {
        table_names.insert(t.name.as_str());
        table_map.insert(t.name.as_str(), t);
        if t.values.is_lists() {
            list_tables.insert(t.name.as_str());
        }
        if let Some(values) = t.values.scalars() {
            table_lens.insert(t.name.as_str(), values.len());
        }

        let mut bad = |reason: String| {
            errors.push(ValidationError::MalformedTable { table: t.name.clone(), reason });
        };

        let mut seen_labels: HashSet<&str> = HashSet::new();
        for a in &t.axes {
            if a.label == t.name {
                bad(format!("has axis label '{}' equal to the table's own name", a.label));
            }
            if !seen_labels.insert(a.label.as_str()) {
                bad(format!("repeats axis label '{}'", a.label));
            }
            if a.levels.is_empty() {
                bad(format!("axis '{}' has no levels", a.label));
            } else {
                let mut seen_lv: HashSet<&str> = HashSet::new();
                for lv in &a.levels {
                    if !seen_lv.insert(lv.as_str()) {
                        bad(format!("axis '{}' repeats level '{lv}'", a.label));
                    }
                }
                if let Some(ds) = &strat_dims {
                    if let Some(&strat_lv) = ds.get(a.dim.as_str()) {
                        if strat_lv != a.levels.as_slice() {
                            bad(format!(
                                "axis '{}' levels do not match dimension '{}'",
                                a.label, a.dim
                            ));
                        }
                    }
                }
            }
        }

        let expected_cells: Option<usize> = {
            let mut prod: Option<usize> = Some(1);
            for a in &t.axes {
                let sz = a.levels.len();
                if sz == 0 {
                    prod = None;
                } else if let Some(p) = prod {
                    match p.checked_mul(sz) {
                        Some(next) => prod = Some(next),
                        None => {
                            bad("axis cardinalities overflow cell count".into());
                            prod = None;
                        }
                    }
                }
            }
            prod
        };
        if let Some(n) = expected_cells {
            table_cell_counts.insert(t.name.as_str(), n);
        }

        match &t.values {
            crate::table::TableValues::Scalars(vs) => {
                if let Some(n) = expected_cells {
                    if vs.len() != n {
                        bad(format!("has {} scalar values for {n} cells", vs.len()));
                    }
                }
            }
            crate::table::TableValues::Lists { offsets, values } => {
                if offsets.is_empty() {
                    bad("has empty offsets list".into());
                } else {
                    if offsets[0] != 0 {
                        bad(format!("has offsets[0] = {} (must be 0)", offsets[0]));
                    }
                    if let Some(n) = expected_cells {
                        if offsets.len() != n + 1 {
                            bad(format!("has {} offsets for {n} cells (expected {})", offsets.len(), n + 1));
                        }
                    }
                    for w in offsets.windows(2) {
                        if w[1] < w[0] {
                            bad(format!("has decreasing offsets ({} followed by {})", w[0], w[1]));
                        }
                    }
                    if let Some(&last) = offsets.last() {
                        if last != values.len() {
                            bad(format!("ends at offset {last} but holds {} values", values.len()));
                        }
                    }
                }
            }
            crate::table::TableValues::External(e) => {
                if !e.scale.is_finite() || e.scale <= 0.0 {
                    bad(format!("has non-positive or non-finite scale {}", e.scale));
                }
                match (&e.default, e.cell) {
                    (None, _) => {}
                    (Some(crate::table::TableDefault::Value(v)), crate::table::CellCount::One) => {
                        if !crate::table::kind_accepts_value(t.kind, *v) {
                            bad(format!("has default {v} outside the range of kind '{}'", t.kind));
                        } else if !(v * e.scale).is_finite() {
                            bad(format!("has default {v} that overflows after scaling by {}", e.scale));
                        }
                    }
                    (Some(crate::table::TableDefault::Value(_)), crate::table::CellCount::Many) => {
                        bad("has scalar default on a list table".into());
                    }
                    (Some(crate::table::TableDefault::EmptyList), crate::table::CellCount::One) => {
                        bad("has empty-list default on a one-value table".into());
                    }
                    (Some(crate::table::TableDefault::EmptyList), crate::table::CellCount::Many) if t.axes.is_empty() => {
                        bad("has empty-list default on a zero-axis list table".into());
                    }
                    (Some(crate::table::TableDefault::EmptyList), crate::table::CellCount::Many) => {}
                }
                for col in &e.ignore {
                    if col == &t.name || t.axes.iter().any(|a| &a.label == col) {
                        bad(format!("ignore list names column '{col}' which is read by the table"));
                    }
                }
            }
        }
    }
    for tf in &model.time_functions {
        tf_names.insert(tf.name.as_str());
    }
    for tr in &model.transitions {
        if !tr_names.insert(tr.name.as_str()) {
            errors.push(ValidationError::DuplicateTransition(tr.name.clone()));
        }
    }

    let mut noise_names: HashSet<&str> = HashSet::new();
    for np in &model.noise_processes {
        for out in np.outputs() {
            if !noise_names.insert(out.as_str()) {
                errors.push(ValidationError::DuplicateNoiseDriver(out.clone()));
            }
        }
    }
    for tr in &model.transitions {
        if let crate::transition::DrawMethod::SharedOverdispersed { driver } = &tr.draw_method {
            if !noise_names.contains(driver.as_str()) {
                errors.push(ValidationError::UnknownNoiseDriver {
                    transition: tr.name.clone(),
                    driver: driver.clone(),
                });
            }
        }
    }

    // ── Stoichiometry checks ──────────────────────────────────────────────────

    for tr in &model.transitions {
        for entry in &tr.stoichiometry {
            let comp = &entry.0;
            let delta = entry.1;
            if !comp_names.contains(comp.as_str()) {
                errors.push(ValidationError::UnknownCompartmentInStoichiometry {
                    transition: tr.name.clone(),
                    compartment: comp.clone(),
                });
            } else if real_comps.contains(comp.as_str()) {
                errors.push(ValidationError::RealCompartmentInStoichiometry {
                    transition: tr.name.clone(),
                    compartment: comp.clone(),
                });
            }
            if delta == 0 {
                errors.push(ValidationError::ZeroDeltaInStoichiometry {
                    transition: tr.name.clone(),
                    compartment: comp.clone(),
                });
            }
        }
    }

    // ── ODE equation checks ───────────────────────────────────────────────────

    let ode_comps: HashSet<&str> = model.ode_equations.iter().map(|e| e.compartment.as_str()).collect();
    for rc in &real_comps {
        if !ode_comps.contains(*rc) {
            errors.push(ValidationError::MissingOdeEquation(rc.to_string()));
        }
    }
    for eq in &model.ode_equations {
        if !real_comps.contains(eq.compartment.as_str()) {
            errors.push(ValidationError::OdeForNonRealCompartment(eq.compartment.clone()));
        }
    }

    let mut const_names: HashSet<&str> = HashSet::new();
    for c in &model.constants {
        if param_names.contains(c.name.as_str()) || !const_names.insert(c.name.as_str()) {
            errors.push(ValidationError::DuplicateConstant(c.name.clone()));
        }
    }

    // ── Expression reference checks ───────────────────────────────────────────

    let ctx = RefCtx { comp_names: &comp_names, param_names: &param_names, const_names: &const_names, table_names: &table_names, list_tables: &list_tables, table_lens: &table_lens, tf_names: &tf_names };

    for tr in &model.transitions {
        check_expr(&tr.rate, &ctx, false, &mut errors);
    }
    check_noise_processes(model, &ctx, &mut errors);
    check_reparameterizations(model, &ctx, &mut errors);
    check_gradient_forcing_basis(model, &mut errors);
    for eq in &model.ode_equations {
        check_expr(&eq.derivative, &ctx, false, &mut errors);
    }
    for obs in &model.observations {
        // projection
        match &obs.projection {
            crate::observation::Projection::CumulativeFlow(tn) => {
                if !tr_names.contains(tn.as_str()) {
                    errors.push(ValidationError::UnknownTransitionInObservation {
                        obs: obs.name.clone(),
                        transition: tn.clone(),
                    });
                }
            }
            crate::observation::Projection::CumulativeFlowSum(tns) => {
                let mut seen = std::collections::HashSet::new();
                for tn in tns {
                    if !tr_names.contains(tn.as_str()) {
                        errors.push(ValidationError::UnknownTransitionInObservation {
                            obs: obs.name.clone(),
                            transition: tn.clone(),
                        });
                    }
                    // The union must be disjoint.
                    if !seen.insert(tn.as_str()) {
                        errors.push(ValidationError::DuplicateFlowInObservation {
                            obs: obs.name.clone(),
                            transition: tn.clone(),
                        });
                    }
                }
            }
            crate::observation::Projection::FlowRatio { numerator, denominator } => {
                // Each side is a flow union in its own right: every name must
                // be a transition and no side may name one twice. The same
                // flow on both sides is the expected shape (`a / (a + b)`).
                for side in [numerator, denominator] {
                    let mut seen = std::collections::HashSet::new();
                    for tn in side {
                        if !tr_names.contains(tn.as_str()) {
                            errors.push(ValidationError::UnknownTransitionInObservation {
                                obs: obs.name.clone(),
                                transition: tn.clone(),
                            });
                        }
                        if !seen.insert(tn.as_str()) {
                            errors.push(ValidationError::DuplicateFlowInObservation {
                                obs: obs.name.clone(),
                                transition: tn.clone(),
                            });
                        }
                    }
                }
            }
            crate::observation::Projection::FlowBindings { bindings, projected } => {
                if bindings.is_empty() {
                    errors.push(ValidationError::MalformedFlowBindings {
                        obs: obs.name.clone(),
                        reason: "bindings list is empty".into(),
                    });
                }
                let mut bnames = std::collections::HashSet::new();
                for b in bindings {
                    if !bnames.insert(b.name.as_str()) {
                        errors.push(ValidationError::MalformedFlowBindings {
                            obs: obs.name.clone(),
                            reason: format!("duplicate flow binding name '{}'", b.name),
                        });
                    }
                    if b.flows.is_empty() {
                        errors.push(ValidationError::MalformedFlowBindings {
                            obs: obs.name.clone(),
                            reason: format!("flow binding '{}' has no flows", b.name),
                        });
                    }
                    let mut seen = std::collections::HashSet::new();
                    for tn in &b.flows {
                        if !tr_names.contains(tn.as_str()) {
                            errors.push(ValidationError::UnknownTransitionInObservation {
                                obs: obs.name.clone(),
                                transition: tn.clone(),
                            });
                        }
                        if !seen.insert(tn.as_str()) {
                            errors.push(ValidationError::DuplicateFlowInObservation {
                                obs: obs.name.clone(),
                                transition: tn.clone(),
                            });
                        }
                    }
                }
                if let Some(e) = projected {
                    check_expr(e, &ctx, false, &mut errors);
                    check_obs_flow_refs_in_stream(e, &obs.name, &bnames, &mut errors);
                }
            }
            crate::observation::Projection::CurrentPop(_)
            | crate::observation::Projection::CurrentPopSum(_)
            | crate::observation::Projection::DerivedExpr(_) => {}
        }
        // likelihood exprs (projected is allowed unless FlowBindings omitted it)
        check_likelihood_exprs(&obs.likelihood, &ctx, &mut errors);
        let allowed_flows: std::collections::HashSet<&str> = match &obs.projection {
            crate::observation::Projection::FlowBindings { bindings, .. } => {
                bindings.iter().map(|b| b.name.as_str()).collect()
            }
            _ => std::collections::HashSet::new(),
        };
        let projected_omitted = matches!(
            &obs.projection,
            crate::observation::Projection::FlowBindings { projected: None, .. }
        );
        for (_, d) in crate::Differentiable::diffables(&obs.likelihood) {
            check_obs_flow_refs_in_stream(&d.expr, &obs.name, &allowed_flows, &mut errors);
            if projected_omitted && expr_mentions_projected(&d.expr) {
                errors.push(ValidationError::MalformedFlowBindings {
                    obs: obs.name.clone(),
                    reason: "likelihood references `projected`, but `projected` is omitted".into(),
                });
            }
        }
        match &obs.likelihood {
            crate::observation::Likelihood::Binomial(l) => {
                check_obs_flow_refs_in_stream(&l.n, &obs.name, &std::collections::HashSet::new(), &mut errors);
                if projected_omitted && expr_mentions_projected(&l.n) {
                    errors.push(ValidationError::MalformedFlowBindings {
                        obs: obs.name.clone(),
                        reason: "likelihood `n` references `projected`, but `projected` is omitted".into(),
                    });
                }
            }
            crate::observation::Likelihood::BetaBinomial(l) => {
                check_obs_flow_refs_in_stream(&l.n, &obs.name, &std::collections::HashSet::new(), &mut errors);
                if projected_omitted && expr_mentions_projected(&l.n) {
                    errors.push(ValidationError::MalformedFlowBindings {
                        obs: obs.name.clone(),
                        reason: "likelihood `n` references `projected`, but `projected` is omitted".into(),
                    });
                }
            }
            _ => {}
        }
    }

    // ── Intervention & event action target checks ─────────────────────────────
    //
    // Interventions (`interventions {}`) and events (`events {}`, with
    // `kind = Event`) both lower to `Intervention` in the IR. Every action
    // names compartment(s) it modifies; a dangling target reaches the runtime
    // as a silent no-op or an out-of-range panic. Validate the names — and
    // recurse into the action value/count/fraction expressions, which may
    // reference params/compartments/tables.
    for iv in &model.interventions {
        let check_target = |comp: &str, errors: &mut Vec<ValidationError>| {
            if !comp_names.contains(comp) {
                errors.push(ValidationError::UnknownCompartmentInIntervention {
                    intervention: iv.name.clone(),
                    compartment: comp.to_string(),
                });
            }
        };
        match iv.fire.schedule() {
            Some(crate::intervention::InterventionSchedule::AtTimesExpr(es)) => {
                for e in es {
                    check_expr(e, &ctx, false, &mut errors);
                }
            }
            Some(crate::intervention::InterventionSchedule::AtUnbound(entries)) => {
                for entry in entries {
                    match entry {
                        crate::intervention::ScheduleEntry::Time(e) => {
                            check_expr(e, &ctx, false, &mut errors);
                        }
                        crate::intervention::ScheduleEntry::List { table, cell } => {
                            match table_map.get(table.as_str()) {
                                None => {
                                    errors.push(ValidationError::MalformedSchedule {
                                        intervention: iv.name.clone(),
                                        reason: format!("references unknown table '{table}'"),
                                    });
                                }
                                Some(t) => {
                                    if !t.values.is_lists() {
                                        errors.push(ValidationError::MalformedSchedule {
                                            intervention: iv.name.clone(),
                                            reason: format!("references non-list table '{table}'"),
                                        });
                                    } else if t.kind != crate::parameter::ParamKind::Instant {
                                        errors.push(ValidationError::MalformedSchedule {
                                            intervention: iv.name.clone(),
                                            reason: format!(
                                                "references list table '{table}' of kind '{}' (expected 'instant')",
                                                t.kind
                                            ),
                                        });
                                    }
                                    if let Some(&n) = table_cell_counts.get(table.as_str()) {
                                        if *cell >= n {
                                            errors.push(ValidationError::MalformedSchedule {
                                                intervention: iv.name.clone(),
                                                reason: format!(
                                                    "references cell {cell} of table '{table}' (has {n} cells)"
                                                ),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        for action in &iv.actions {
            use crate::intervention::Action;
            match action {
                Action::FractionTransfer(ft) => {
                    check_target(&ft.src, &mut errors);
                    if let Some(d) = &ft.dst {
                        check_target(d, &mut errors);
                    }
                    check_expr(&ft.fraction, &ctx, false, &mut errors);
                }
                Action::AbsoluteTransfer(at) => {
                    check_target(&at.src, &mut errors);
                    if let Some(d) = &at.dst {
                        check_target(d, &mut errors);
                    }
                    check_expr(&at.count, &ctx, false, &mut errors);
                }
                Action::GroupedTransfer(gt) => {
                    let malformed = |reason: String, errors: &mut Vec<ValidationError>| {
                        errors.push(ValidationError::MalformedGroupedTransfer {
                            intervention: iv.name.clone(),
                            reason,
                        });
                    };
                    for (src, dst) in &gt.pairs {
                        check_target(src, &mut errors);
                        if let Some(d) = dst {
                            check_target(d, &mut errors);
                        }
                    }
                    if gt.pairs.len() < 2 {
                        malformed(
                            "lists fewer than two (source, destination) pairs".into(),
                            &mut errors,
                        );
                    }
                    let mut seen: HashSet<&str> = HashSet::new();
                    if let Some(dup) = gt.sources().find(|s| !seen.insert(s)) {
                        malformed(
                            format!("lists the source cell '{dup}' more than once"),
                            &mut errors,
                        );
                    }
                    let cells = || {
                        gt.pairs.iter().flat_map(|(s, d)| {
                            std::iter::once(s.as_str()).chain(d.as_deref())
                        })
                    };
                    if cells().any(|c| real_comps.contains(c))
                        && cells().any(|c| int_comps.contains(c))
                    {
                        malformed("mixes integer and real compartments".into(), &mut errors);
                    }
                    check_expr(gt.amount_expr(), &ctx, false, &mut errors);
                }
                Action::Set(s) => {
                    check_target(&s.compartment, &mut errors);
                    check_expr(&s.value, &ctx, false, &mut errors);
                }
                Action::Add(a) => {
                    check_target(&a.compartment, &mut errors);
                    check_expr(&a.count, &ctx, false, &mut errors);
                }
            }
        }
    }

    // ── Derived compartment checks ────────────────────────────────────────────
    let mut seen_derived: HashSet<&str> = HashSet::new();
    for dc in &model.derived_compartments {
        if comp_names.contains(dc.name.as_str()) || !seen_derived.insert(dc.name.as_str()) {
            errors.push(ValidationError::DuplicateCompartment(dc.name.clone()));
        }
        check_expr(&dc.expr, &ctx, false, &mut errors);
    }

    // ── Balance constraint target check ────────────────────────────────────────
    //
    // The balance constraint overwrites its target compartment with `expr`
    // every substep. A dangling target silently does nothing.
    if let Some(b) = &model.balance {
        if !comp_names.contains(b.target.as_str()) {
            errors.push(ValidationError::UnknownCompartmentInBalance(b.target.clone()));
        }
        check_expr(&b.expr, &ctx, false, &mut errors);
    }

    // ── Initial-condition key checks ───────────────────────────────────────────
    //
    // Every init key must resolve to a declared (expanded) compartment — a
    // stratified model can otherwise carry an init value for nonexistent `S`
    // while the real cells (e.g. `S_child_kano`) default to zero, silently
    // starting the epidemic in an empty population. Each entry's expressions
    // are name-checked too.
    //
    // ── Initial-condition value domain checks ──────────────────────────────────
    //
    // A deterministic entry whose expression folds to a constant has a static
    // value. A fractional count, a negative count or a non-finite value would
    // start the run in a population the author did not write, so these are
    // rejected here at the contract boundary:
    //   - non-finite (NaN / ±inf) for any compartment,
    //   - negative for any compartment (a count is nonnegative, int or real),
    //   - non-integer for integer compartments (a near-integer tolerance allows
    //     for float round-trip noise; a clearly fractional value errors).
    // Real compartments may hold fractional (but finite, nonnegative) values.
    // An init expression that is not constant-foldable (it reads a parameter,
    // another compartment, a table) has no static value to range-check; it is
    // produced (and bounds-enforced) at sim/inference time.
    {
        use crate::model::InitSpec;
        // Tolerance for the integer check: a value within this of its nearest
        // integer is treated as that integer (absorbs float round-trip noise
        // like 3.0000000001).
        const INT_TOL: f64 = 1e-9;
        let check_init_key = |comp: &str, errors: &mut Vec<ValidationError>| {
            if !comp_names.contains(comp) {
                errors.push(ValidationError::UnknownCompartmentInInitialConditions(
                    comp.to_string(),
                ));
            }
        };
        let check_init_value = |comp: &str, v: f64, errors: &mut Vec<ValidationError>| {
            // Only meaningful for declared compartments; the key check above
            // already reports an unknown name, so skip the value check for it
            // (we can't classify int-vs-real for a name we don't know).
            if !comp_names.contains(comp) {
                return;
            }
            if !v.is_finite() {
                errors.push(ValidationError::InitialValueNotFinite {
                    compartment: comp.to_string(),
                    value: v,
                });
                return;
            }
            if v < 0.0 {
                errors.push(ValidationError::InitialValueNegative {
                    compartment: comp.to_string(),
                    value: v,
                });
                return;
            }
            if int_comps.contains(comp) && (v - v.round()).abs() > INT_TOL {
                errors.push(ValidationError::InitialValueNotInteger {
                    compartment: comp.to_string(),
                    value: v,
                });
            }
        };
        for (k, spec) in &model.initial_conditions {
            check_init_key(k, &mut errors);
            for e in spec.exprs() {
                check_expr(e, &ctx, false, &mut errors);
            }
            // A law's admissible set is selected by the compartment's kind: a
            // continuous law seeds no count, and a count law seeds no
            // reservoir. The OCaml frontend reports this with a located E344;
            // this is the contract-boundary net, so a hand-written or drifted
            // IR cannot start an integer compartment from a Normal.
            match spec {
                InitSpec::Deterministic(_) => {}
                InitSpec::Count(law) => {
                    if comp_names.contains(k.as_str()) && !int_comps.contains(k.as_str()) {
                        errors.push(ValidationError::InitLawKindMismatch {
                            compartment: k.clone(),
                            law: law.name().to_string(),
                            expected: "an integer compartment",
                        });
                    }
                }
                InitSpec::Real(law) => {
                    if comp_names.contains(k.as_str()) && int_comps.contains(k.as_str()) {
                        errors.push(ValidationError::InitLawKindMismatch {
                            compartment: k.clone(),
                            law: law.name().to_string(),
                            expected: "a real compartment",
                        });
                    }
                }
            }
            // A law on the `balance {}` target is discarded: the balance stage
            // overwrites its compartment after every substep, so the draw never
            // survives to t=0+dt. Mirrors E345 in the OCaml frontend.
            if spec.is_law() && model.balance.as_ref().is_some_and(|b| &b.target == k) {
                errors.push(ValidationError::InitLawOnBalanceTarget(k.clone()));
            }
            // A literal (or arithmetic over literals) still has a static value,
            // and the range checks above are the only thing standing between a
            // typo and a model that starts in a negative or fractional
            // population. Fold it here rather than at emission, so the check
            // reaches a constant entry sitting beside a parameterized one.
            //
            // Only for a deterministic entry. A law's mean is not the value the
            // compartment starts at — a `poisson(rate = 0.4)` seed is a legal
            // draw of 0 or 1 whose mean is fractional, so range-checking the
            // mean would reject a well-formed model.
            if let InitSpec::Deterministic(e) = spec {
                if let Some(v) = const_fold(e) {
                    check_init_value(k, v, &mut errors);
                }
            }
        }

        // Dependency cycle: an init entry may read another
        // compartment's initial value, so the entries are evaluated in
        // topological order. `A = B + 1` beside `B = A - 1` has no order to
        // evaluate in. Mirrors E515 in the OCaml validator.
        if let Err(cycle) = crate::init_order::topo(&model.initial_conditions, &model.bindings) {
            errors.push(ValidationError::InitialConditionCycle(cycle));
        }
    }

    // ── Generated quantities: state-expression legality ────────────────────────
    // A quantity's state expression is the shared `Expr` restricted to a
    // validated subset. Name-resolution reuses `check_expr` (above); the
    // forbidden-leaf + transitive-`BindingRef` legality is enforced here, at the
    // load boundary, because a constructor-only check over the quantity `Expr`
    // alone cannot see a forbidden leaf reached through a binding body. (LICM does
    // not process quantity bodies, so a `PerEvalRef` never appears legitimately.)
    if !model.quantities.is_empty() {
        let bindings_map: std::collections::HashMap<&str, &Expr> =
            model.bindings.iter().map(|b| (b.name.as_str(), &b.expr)).collect();
        for q in &model.quantities {
            for e in quantity_state_exprs(&q.body) {
                check_expr(e, &ctx, false, &mut errors);
                let mut seen: HashSet<&str> = HashSet::new();
                check_quantity_legal(e, &bindings_map, &q.name, &mut errors, &mut seen);
            }
        }
    }

    // ── Simulation horizon ordering ───────────────────────────────────────────
    //
    // Nothing else in the pipeline checks this. An inverted or degenerate
    // horizon (`t_end <= t_start`) is not caught by the backends: the output
    // grid comes out empty, every stepper's loop body never executes, and the
    // run exits 0 with a header-only TSV — a silent wrong answer that reads as
    // "the model produced nothing". Non-finite bounds are the same class
    // (NaN/inf propagate into the grid). Checked here, at the single load
    // boundary every command goes through.
    //
    // Skipped while `t_end_anchor` is set. An unresolved anchored
    // horizon bakes `t_end = NaN` on purpose, so this check would fire on every
    // anchored model at load — before any command has had the chance to bind
    // data and resolve it — and would report "not a forward interval" for a
    // model whose horizon is simply not a number yet. The anchored case has its
    // own guard at the one place it matters: `CompiledModel::new` refuses an
    // unresolved anchor by name. Once the resolver substitutes, the anchor field
    // is cleared and this check applies again to the resolved value. An
    // anchored START (`t_start_anchor`) is skipped for the same reason.
    {
        let t_start = model.simulation.t_start;
        let t_end   = model.simulation.t_end;
        if model.simulation.t_end_anchor.is_none()
            && model.simulation.t_start_anchor.is_none()
            && !(t_start.is_finite() && t_end.is_finite() && t_end > t_start)
        {
            errors.push(ValidationError::InvalidHorizon { t_start, t_end });
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(())
}

/// Collect every state `Expr` a quantity body evaluates against latent state: the
/// `State` source expr plus any reduction-threshold expr. `Derived` reduction
/// arithmetic has no state `Expr` (its leaves are `QRef`/param/const), so it
/// contributes none.
fn quantity_state_exprs(body: &QuantityBody) -> Vec<&Expr> {
    let mut out = Vec::new();
    match body {
        QuantityBody::Reduced { source, reduce } => {
            // A `State` source is a state expr (name-checked + legality-checked);
            // an `Observation` source reduces `y_sim`, not a state expr — nothing
            // to check here (its stream ref is validated separately). Reduction
            // thresholds below are state exprs in either case.
            if let QuantitySource::State(e) = source {
                out.push(e);
            }
            if let Some(r) = reduce {
                match r {
                    TemporalReduce::Value(ValueReduce::CountAbove(t))
                    | TemporalReduce::Value(ValueReduce::CountBelow(t)) => out.push(t),
                    TemporalReduce::Time(TimeReduce::FirstAbove(t))
                    | TemporalReduce::Time(TimeReduce::FirstBelow(t))
                    | TemporalReduce::Time(TimeReduce::LastAbove(t))
                    | TemporalReduce::Time(TimeReduce::LastBelow(t)) => out.push(t),
                    _ => {}
                }
            }
        }
        QuantityBody::Derived(_) => {}
    }
    out
}

/// Reject the leaves meaningless in a quantity (read at output cadence over a
/// finished trajectory) — `Dt`, `Projected`, `ObsColumnRef`, `PerEvalRef`,
/// `ObsAnchor` and `ForcingBasis` — anywhere in the tree, recursing
/// transitively through `BindingRef` over `model.bindings`
/// so a forbidden leaf cannot be smuggled in via a binding body. `seen` guards a
/// (malformed) binding cycle. Name-resolution is `check_expr`'s job, not this.
fn check_quantity_legal<'a>(
    expr: &'a Expr,
    bindings: &std::collections::HashMap<&'a str, &'a Expr>,
    quantity: &str,
    errors: &mut Vec<ValidationError>,
    seen: &mut HashSet<&'a str>,
) {
    fn forbid(errors: &mut Vec<ValidationError>, quantity: &str, leaf: &str) {
        errors.push(ValidationError::QuantityForbiddenLeaf {
            quantity: quantity.to_string(),
            leaf: leaf.to_string(),
        });
    }
    match expr {
        Expr::Dt(_) => forbid(errors, quantity, "dt"),
        Expr::Projected(_) => forbid(errors, quantity, "projected"),
        Expr::ObsColumnRef(_) => forbid(errors, quantity, "obs_column_ref"),
        Expr::ObsFlowRef(_) => forbid(errors, quantity, "obs_flow_ref"),
        Expr::PerEvalRef(_) => forbid(errors, quantity, "per_eval_ref"),
        // An observation anchor is a forcing knot, not a value a
        // quantity can read — and a quantity that wants one writes
        // `value_at(…, last_obs)`, which is a `TimeAnchor`, not this node.
        Expr::ObsAnchor(_) => forbid(errors, quantity, "obs_anchor"),
        Expr::ForcingBasis(_) => forbid(errors, quantity, "forcing_basis"),
        Expr::Const(_) | Expr::UnitLiteral(_) | Expr::Time(_) | Expr::Param(_) | Expr::ConstRef(_) | Expr::Pop(_)
        | Expr::PopSum(_) | Expr::TimeFunc(_) => {}
        Expr::BinOp(w) => {
            check_quantity_legal(&w.bin_op.left, bindings, quantity, errors, seen);
            check_quantity_legal(&w.bin_op.right, bindings, quantity, errors, seen);
        }
        Expr::UnOp(w) => check_quantity_legal(&w.un_op.arg, bindings, quantity, errors, seen),
        Expr::Cond(w) => {
            check_quantity_legal(&w.cond.pred, bindings, quantity, errors, seen);
            check_quantity_legal(&w.cond.then, bindings, quantity, errors, seen);
            check_quantity_legal(&w.cond.else_, bindings, quantity, errors, seen);
        }
        Expr::TableLookup(w) => {
            for idx in &w.table_lookup.indices {
                check_quantity_legal(idx, bindings, quantity, errors, seen);
            }
        }
        Expr::UncheckedDim(w) => {
            check_quantity_legal(&w.unchecked_dim.inner, bindings, quantity, errors, seen);
        }
        Expr::Reduce(w) => {
            for t in &w.reduce {
                check_quantity_legal(t, bindings, quantity, errors, seen);
            }
        }
        Expr::BindingRef(w) => {
            let name = w.binding_ref.as_str();
            if let Some(&body) = bindings.get(name) {
                // Insert→recurse→remove: bounds a malformed cycle without barring
                // a binding legitimately reached via two paths in the DAG.
                if seen.insert(name) {
                    check_quantity_legal(body, bindings, quantity, errors, seen);
                    seen.remove(name);
                }
            }
            // Unknown binding name → resolved/errored at CompiledModel::new.
        }
    }
}

/// The static value of an expression built purely from literals, or `None` if
/// any leaf is dynamic (a parameter, a compartment, a table, time).
///
/// Only the initial-condition range checks use this — an init entry that folds
/// to a number is exactly the case where "starts at -5" or "starts at 3.7
/// individuals" is knowable before the run, and rejecting it there is cheaper
/// than a trajectory that silently truncates.
fn const_fold(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Const(c) => Some(c.value),
        Expr::BinOp(w) => {
            let l = const_fold(&w.bin_op.left)?;
            let r = const_fold(&w.bin_op.right)?;
            match w.bin_op.op {
                crate::expr::BinOp::Add => Some(l + r),
                crate::expr::BinOp::Sub => Some(l - r),
                crate::expr::BinOp::Mul => Some(l * r),
                crate::expr::BinOp::Div => Some(l / r),
                crate::expr::BinOp::Pow => Some(l.powf(r)),
                _ => None,
            }
        }
        Expr::UnOp(w) => {
            let a = const_fold(&w.un_op.arg)?;
            match w.un_op.op {
                crate::expr::UnOp::Neg => Some(-a),
                crate::expr::UnOp::Exp => Some(a.exp()),
                crate::expr::UnOp::Log => Some(a.ln()),
                crate::expr::UnOp::Sqrt => Some(a.sqrt()),
                crate::expr::UnOp::Abs => Some(a.abs()),
                crate::expr::UnOp::Floor => Some(a.floor()),
                crate::expr::UnOp::Ceil => Some(a.ceil()),
                crate::expr::UnOp::Sin => Some(a.sin()),
                crate::expr::UnOp::Cos => Some(a.cos()),
                crate::expr::UnOp::Tanh => Some(a.tanh()),
            }
        }
        _ => None,
    }
}

/// Every `forcing_basis` inside a gradient map — a transition's `rate_grad`,
/// `rate_state_grad` or `sigma_sq_grad`, an observation argument's gradient,
/// an initial condition's — must name a spline forcing and a basis index below
/// its basis count. The runtime
/// refuses the same at resolution; this names the fault at the IR boundary.
/// Every rule about `forcing_basis`, for a loader that does not run the whole
/// battery (`sim::CompiledModel::new`, so library callers are covered as well
/// as the CLI loaders): no basis node in any model expression
/// ([`check_misplaced_forcing_basis`]), and every one in a gradient map naming
/// a spline forcing and an index below its basis count
/// ([`check_gradient_forcing_basis`]).
pub fn validate_forcing_basis(model: &Model) -> Result<(), Vec<ValidationError>> {
    let mut errors = Vec::new();
    check_misplaced_forcing_basis(model, &mut errors);
    check_gradient_forcing_basis(model, &mut errors);
    if errors.is_empty() { Ok(()) } else { Err(errors) }
}

/// The `forcing_basis` nodes anywhere in `e`.
fn basis_nodes<'a>(e: &'a Expr, out: &mut Vec<&'a crate::expr::ForcingBasisRef>) {
    match e {
        Expr::ForcingBasis(w) => out.push(&w.forcing_basis),
        Expr::BinOp(w) => {
            basis_nodes(&w.bin_op.left, out);
            basis_nodes(&w.bin_op.right, out);
        }
        Expr::UnOp(w) => basis_nodes(&w.un_op.arg, out),
        Expr::Cond(w) => {
            basis_nodes(&w.cond.pred, out);
            basis_nodes(&w.cond.then, out);
            basis_nodes(&w.cond.else_, out);
        }
        Expr::TableLookup(w) => w.table_lookup.indices.iter().for_each(|i| basis_nodes(i, out)),
        Expr::UncheckedDim(w) => basis_nodes(&w.unchecked_dim.inner, out),
        Expr::Reduce(w) => w.reduce.iter().for_each(|t| basis_nodes(t, out)),
        Expr::Const(_) | Expr::UnitLiteral(_) | Expr::Param(_) | Expr::ConstRef(_) | Expr::Pop(_) | Expr::PopSum(_) | Expr::Time(_)
        | Expr::Dt(_) | Expr::TimeFunc(_) | Expr::Projected(_) | Expr::BindingRef(_)
        | Expr::PerEvalRef(_) | Expr::ObsColumnRef(_) | Expr::ObsFlowRef(_) | Expr::ObsAnchor(_) => {}
    }
}

/// A `forcing_basis` in any model expression — a rate, σ², an ODE derivative,
/// a binding, a forcing's own expressions or lag, an effect amount or
/// parametric schedule, the balance, an initial condition, an observation
/// projection or likelihood argument, a quantity — is misplaced: only the
/// compiler's gradient maps may hold one. The matches over forcing kinds and
/// likelihoods are exhaustive, so a new one must declare its expressions here.
fn check_misplaced_forcing_basis(model: &Model, errors: &mut Vec<ValidationError>) {
    use crate::observation::{Likelihood, Projection};
    use crate::time_func::{BSplineKnots, TimeFuncKind as K};
    use crate::Differentiable;
    let mut sites: Vec<&Expr> = Vec::new();
    for tr in &model.transitions {
        sites.push(&tr.rate);
        if let crate::transition::DrawMethod::Overdispersed { sigma_sq, .. } = &tr.draw_method {
            sites.push(sigma_sq);
        }
    }
    for np in &model.noise_processes {
        sites.push(np.sigma_sq());
        if let crate::transition::NoiseProcess::JointGamma {
            allocation: crate::transition::VarianceAllocation::Components { components },
            ..
        } = np
        {
            sites.extend(components.iter().map(|c| &c.fraction));
        }
    }
    sites.extend(model.ode_equations.iter().map(|eq| &eq.derivative));
    sites.extend(model.bindings.iter().map(|b| &b.expr));
    sites.extend(model.per_eval_bindings.iter().map(|b| &b.expr));
    for tf in &model.time_functions {
        sites.extend(&tf.lag);
        match &tf.kind {
            K::Sinusoidal(x) => sites.extend([&x.amplitude, &x.period, &x.phase, &x.baseline]),
            K::Piecewise(x) => sites.extend(x.breakpoints.iter().chain(&x.values)),
            K::Interpolated(x) => match &x.source {
                crate::time_func::InterpSource::Knots { times, values } =>
                    sites.extend(times.iter().chain(values)),
                // Numbers read from a file when the model runs: no expression.
                crate::time_func::InterpSource::External(_) => {}
            },
            K::Periodic(x) => sites.extend(std::iter::once(&x.period).chain(&x.values)),
            K::Fourier(x) => {
                sites.push(&x.period);
                sites.extend(x.harmonics.iter().flat_map(|(a, b)| [a, b]));
            }
            K::PeriodicSpline(x) => sites.extend(std::iter::once(&x.period).chain(&x.coefs)),
            K::BSpline(x) => {
                match &x.knots {
                    BSplineKnots::Uniform { lower, upper, .. } => sites.extend([lower, upper]),
                    BSplineKnots::Explicit { breakpoints } => sites.extend(breakpoints),
                }
                sites.extend(x.coefs.exprs());
            }
        }
    }
    for iv in &model.interventions {
        for action in &iv.actions {
            use crate::intervention::Action;
            sites.push(match action {
                Action::FractionTransfer(a) => &a.fraction,
                Action::AbsoluteTransfer(a) => &a.count,
                Action::GroupedTransfer(a) => a.amount_expr(),
                Action::Set(a) => &a.value,
                Action::Add(a) => &a.count,
            });
        }
        match &iv.fire {
            crate::intervention::FireSource::Scheduled(
                crate::intervention::InterventionSchedule::AtTimesExpr(ts),
            ) => sites.extend(ts),
            crate::intervention::FireSource::Scheduled(
                crate::intervention::InterventionSchedule::AtUnbound(entries),
            ) => {
                for entry in entries {
                    if let crate::intervention::ScheduleEntry::Time(e) = entry {
                        sites.push(e);
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(b) = &model.balance {
        sites.push(&b.expr);
    }
    for dc in &model.derived_compartments {
        sites.push(&dc.expr);
    }
    for (_, spec) in &model.initial_conditions {
        sites.extend(spec.exprs());
    }
    for obs in &model.observations {
        match &obs.projection {
            Projection::DerivedExpr(e)
            | Projection::FlowBindings { projected: Some(e), .. } => sites.push(e),
            _ => {}
        }
        sites.extend(obs.likelihood.diffables().into_iter().map(|(_, d)| &d.expr));
        match &obs.likelihood {
            Likelihood::Binomial(l) => sites.push(&l.n),
            Likelihood::BetaBinomial(l) => sites.push(&l.n),
            Likelihood::Poisson(_) | Likelihood::NegBinomial(_) | Likelihood::Normal(_)
            | Likelihood::Beta(_) | Likelihood::Bernoulli(_) | Likelihood::ZeroInflatedNegBinomial(_) => {}
        }
    }
    for q in &model.quantities {
        sites.extend(quantity_state_exprs(&q.body));
    }
    let mut found = Vec::new();
    for e in sites {
        basis_nodes(e, &mut found);
    }
    errors.extend(found.into_iter().map(|b| ValidationError::ForcingBasisOutsideGradient {
        forcing: b.name.clone(),
        index: b.index,
    }));
}

fn check_gradient_forcing_basis(model: &Model, errors: &mut Vec<ValidationError>) {
    use crate::deriv::DerivEntry;
    use crate::Differentiable;
    let counts: std::collections::HashMap<&str, &crate::time_func::TimeFuncKind> = model
        .time_functions
        .iter()
        .map(|tf| (tf.name.as_str(), &tf.kind))
        .collect();
    fn walk(
        e: &Expr,
        counts: &std::collections::HashMap<&str, &crate::time_func::TimeFuncKind>,
        errors: &mut Vec<ValidationError>,
    ) {
        use crate::expr::BasisSpace;
        match e {
            Expr::ForcingBasis(w) => {
                let (forcing, index, space) = (&w.forcing_basis.name, w.forcing_basis.index, w.forcing_basis.space);
                let label = match space {
                    BasisSpace::Spline => "",
                    BasisSpace::Whitened => " (whitened)",
                    BasisSpace::Linear => " (linear)",
                };
                let reason = match counts.get(forcing.as_str()).map(|k| k.basis_count(space)) {
                    None => Some("no forcing in this model".to_string()),
                    Some(None) if space.is_spline() => {
                        Some(format!("forcing '{forcing}', which is not a spline and has no basis"))
                    }
                    Some(None) => Some(format!(
                        "forcing '{forcing}', which has no {} basis (only a bspline with smooth coefficients has one)",
                        label.trim_matches(|c| c == ' ' || c == '(' || c == ')')
                    )),
                    Some(Some(n)) if index as usize >= n => Some(format!(
                        "basis {index}{label} of forcing '{forcing}', which has {n} basis functions"
                    )),
                    Some(Some(_)) => None,
                };
                if let Some(reason) = reason {
                    errors.push(ValidationError::ForcingBasisBadTarget { forcing: forcing.clone(), index, reason });
                }
            }
            Expr::BinOp(w) => {
                walk(&w.bin_op.left, counts, errors);
                walk(&w.bin_op.right, counts, errors);
            }
            Expr::UnOp(w) => walk(&w.un_op.arg, counts, errors),
            Expr::Cond(w) => {
                walk(&w.cond.pred, counts, errors);
                walk(&w.cond.then, counts, errors);
                walk(&w.cond.else_, counts, errors);
            }
            Expr::TableLookup(w) => w.table_lookup.indices.iter().for_each(|i| walk(i, counts, errors)),
            Expr::UncheckedDim(w) => walk(&w.unchecked_dim.inner, counts, errors),
            Expr::Reduce(w) => w.reduce.iter().for_each(|t| walk(t, counts, errors)),
            Expr::Const(_) | Expr::UnitLiteral(_) | Expr::Param(_) | Expr::ConstRef(_) | Expr::Pop(_) | Expr::PopSum(_) | Expr::Time(_)
            | Expr::Dt(_) | Expr::TimeFunc(_) | Expr::Projected(_) | Expr::BindingRef(_)
            | Expr::PerEvalRef(_) | Expr::ObsColumnRef(_) | Expr::ObsFlowRef(_) | Expr::ObsAnchor(_) => {}
        }
    }
    let mut each = |entry: &DerivEntry| {
        if let DerivEntry::Grad(e) = entry {
            walk(e, &counts, errors);
        }
    };
    for tr in &model.transitions {
        tr.rate_grad.values().for_each(&mut each);
        tr.rate_state_grad.iter().for_each(|(_, d)| each(d));
        if let crate::transition::DrawMethod::Overdispersed { sigma_sq_grad, .. } = &tr.draw_method {
            sigma_sq_grad.values().for_each(&mut each);
        }
    }
    for np in &model.noise_processes {
        if let crate::transition::NoiseProcess::IndependentGamma { sigma_sq_grad, .. } = np {
            sigma_sq_grad.values().for_each(&mut each);
        }
    }
    for obs in &model.observations {
        obs.projection_state_grad.iter().for_each(|(_, d)| each(d));
        obs.projection_flow_grad.iter().for_each(|(_, d)| each(d));
        for (_, d) in obs.likelihood.diffables() {
            d.grad.values().for_each(&mut each);
            if let Some(p) = &d.proj_grad {
                each(p);
            }
            d.flow_grad.iter().for_each(|(_, fd)| each(fd));
        }
    }
    for grads in model.ic_grad.values() {
        grads.values().for_each(&mut each);
    }
}

fn first_disallowed_joint_dep<'a>(
    e: &'a Expr,
    bindings: &std::collections::HashMap<&'a str, &'a Expr>,
    visited: &mut HashSet<&'a str>,
) -> Option<String> {
    match e {
        Expr::Const(_) | Expr::UnitLiteral(_) | Expr::Param(_) | Expr::ConstRef(_) => None,
        Expr::Pop(w) => Some(format!("compartment '{}'", w.pop)),
        Expr::PopSum(w) => Some(format!("compartments [{}]", w.pop_sum.join(", "))),
        Expr::Time(_) => Some("simulation time `t`".into()),
        Expr::Dt(_) => Some("substep `dt`".into()),
        Expr::TimeFunc(w) => Some(format!("forcing '{}'", w.time_func.name)),
        Expr::ForcingBasis(w) => Some(format!("forcing '{}'", w.forcing_basis.name)),
        Expr::ObsColumnRef(w) => Some(format!("observation column '{}'", w.obs_column_ref)),
        Expr::ObsFlowRef(w) => Some(format!("observation flow binding '{}'", w.obs_flow_ref)),
        Expr::ObsAnchor(_) => Some("observation anchor".into()),
        Expr::Projected(_) => Some("`projected`".into()),
        Expr::BindingRef(w) => {
            let name = w.binding_ref.as_str();
            if !visited.insert(name) {
                return None;
            }
            let res = bindings
                .get(name)
                .and_then(|be| first_disallowed_joint_dep(be, bindings, visited));
            visited.remove(name);
            res
        }
        Expr::PerEvalRef(w) => {
            let name = w.per_eval_ref.as_str();
            if !visited.insert(name) {
                return None;
            }
            let res = bindings
                .get(name)
                .and_then(|be| first_disallowed_joint_dep(be, bindings, visited));
            visited.remove(name);
            res
        }
        Expr::UnOp(w) => first_disallowed_joint_dep(&w.un_op.arg, bindings, visited),
        Expr::UncheckedDim(w) => first_disallowed_joint_dep(&w.unchecked_dim.inner, bindings, visited),
        Expr::BinOp(w) => first_disallowed_joint_dep(&w.bin_op.left, bindings, visited)
            .or_else(|| first_disallowed_joint_dep(&w.bin_op.right, bindings, visited)),
        Expr::Cond(w) => first_disallowed_joint_dep(&w.cond.pred, bindings, visited)
            .or_else(|| first_disallowed_joint_dep(&w.cond.then, bindings, visited))
            .or_else(|| first_disallowed_joint_dep(&w.cond.else_, bindings, visited)),
        Expr::Reduce(w) => w
            .reduce
            .iter()
            .find_map(|t| first_disallowed_joint_dep(t, bindings, visited)),
        Expr::TableLookup(w) => w
            .table_lookup
            .indices
            .iter()
            .find_map(|i| first_disallowed_joint_dep(i, bindings, visited)),
    }
}

fn cartesian_levels(axes: &[crate::transition::NoiseAxis]) -> Vec<Vec<String>> {
    let mut acc: Vec<Vec<String>> = vec![vec![]];
    for ax in axes {
        let mut next = Vec::with_capacity(acc.len().saturating_mul(ax.levels.len()));
        for prefix in &acc {
            for lv in &ax.levels {
                let mut row = prefix.clone();
                row.push(lv.clone());
                next.push(row);
            }
        }
        acc = next;
    }
    acc
}

fn check_map_expr(
    map_name: &str,
    where_: &str,
    expr: &crate::reparam::MapExpr,
    arity: usize,
    max_shared: usize,
    constants: &HashSet<&str>,
    errors: &mut Vec<ValidationError>,
) {
    use crate::reparam::MapExpr;
    match expr {
        MapExpr::Const(v) => {
            if !v.is_finite() {
                errors.push(ValidationError::MalformedReparameterization {
                    name: map_name.to_string(),
                    reason: format!("{where_} contains non-finite constant {v}"),
                });
            }
        }
        MapExpr::Var(i) => {
            if *i >= arity {
                errors.push(ValidationError::MalformedReparameterization {
                    name: map_name.to_string(),
                    reason: format!("{where_} references out-of-range local variable {i} (arity {arity})"),
                });
            }
        }
        MapExpr::Shared(i) => {
            if *i >= max_shared {
                errors.push(ValidationError::MalformedReparameterization {
                    name: map_name.to_string(),
                    reason: format!("{where_} references out-of-range or forward shared slot {i} (limit {max_shared})"),
                });
            }
        }
        MapExpr::ConstRef(c) => {
            if !constants.contains(c.as_str()) {
                errors.push(ValidationError::MalformedReparameterization {
                    name: map_name.to_string(),
                    reason: format!("{where_} references unknown model constant '{c}'"),
                });
            }
        }
        MapExpr::BinOp(b) => {
            check_map_expr(map_name, where_, &b.left, arity, max_shared, constants, errors);
            check_map_expr(map_name, where_, &b.right, arity, max_shared, constants, errors);
        }
        MapExpr::UnOp(u) => check_map_expr(map_name, where_, &u.arg, arity, max_shared, constants, errors),
        MapExpr::Cond(c) => {
            check_map_expr(map_name, where_, &c.pred, arity, max_shared, constants, errors);
            check_map_expr(map_name, where_, &c.then, arity, max_shared, constants, errors);
            check_map_expr(map_name, where_, &c.else_, arity, max_shared, constants, errors);
        }
    }
}

fn check_reparameterizations(model: &Model, ctx: &RefCtx<'_>, errors: &mut Vec<ValidationError>) {
    use crate::parameter::ParamKind;
    use crate::reparam::{MapDerivative, MapSecondDerivEntry};
    let is_disallowed_kind = |k: ParamKind| matches!(k, ParamKind::Count | ParamKind::Instant);
    let param_kinds: std::collections::HashMap<&str, Option<ParamKind>> = model
        .parameters
        .iter()
        .map(|p| (p.name.as_str(), p.param_kind))
        .collect();
    let noise_names: HashSet<&str> = model
        .noise_processes
        .iter()
        .flat_map(|np| np.outputs().iter().map(|s| s.as_str()))
        .collect();
    let mut seen_maps: HashSet<&str> = HashSet::with_capacity(model.reparameterizations.len());
    for rp in &model.reparameterizations {
        let mut bad = |reason: String| {
            errors.push(ValidationError::MalformedReparameterization {
                name: rp.name.clone(),
                reason,
            });
        };
        if !seen_maps.insert(rp.name.as_str()) {
            bad("is declared more than once".to_string());
        }
        if ctx.param_names.contains(rp.name.as_str()) {
            bad("has the same name as a model parameter".to_string());
        }
        let k = rp.targets.len();
        if k == 0 {
            bad("lists no target parameters".to_string());
        }
        if rp.coordinates.len() != k {
            bad(format!("has {} coordinates for {k} targets", rp.coordinates.len()));
        }
        let mut seen_targets: HashSet<&str> = HashSet::with_capacity(k);
        for t in &rp.targets {
            if !ctx.param_names.contains(t.as_str()) {
                bad(format!("targets unknown parameter '{t}'"));
            } else if let Some(Some(kind)) = param_kinds.get(t.as_str()) {
                if is_disallowed_kind(*kind) {
                    bad(format!("targets parameter '{t}' of disallowed kind '{}'", kind.as_str()));
                }
            }
            if !seen_targets.insert(t.as_str()) {
                bad(format!("targets parameter '{t}' more than once"));
            }
        }
        let mut seen_coords: HashSet<&str> = HashSet::with_capacity(k);
        for (idx, c) in rp.coordinates.iter().enumerate() {
            if c.local_id != idx {
                bad(format!("coordinate '{}' has local_id {} (expected {idx})", c.name, c.local_id));
            }
            if !seen_coords.insert(c.name.as_str()) {
                bad(format!("declares coordinate '{}' more than once", c.name));
            }
            if is_disallowed_kind(c.kind) {
                bad(format!("coordinate '{}' has disallowed kind '{}'", c.name, c.kind.as_str()));
            }
            if c.name == "t"
                || c.name == "dt"
                || ctx.param_names.contains(c.name.as_str())
                || ctx.comp_names.contains(c.name.as_str())
                || ctx.const_names.contains(c.name.as_str())
                || ctx.table_names.contains(c.name.as_str())
                || ctx.tf_names.contains(c.name.as_str())
                || noise_names.contains(c.name.as_str())
            {
                bad(format!("coordinate '{}' collides with an existing model name", c.name));
            }
        }
        if rp.to_model.len() != k {
            bad(format!("has {} to_model expressions for {k} targets", rp.to_model.len()));
        }
        if rp.from_model.len() != k {
            bad(format!("has {} from_model expressions for {k} coordinates", rp.from_model.len()));
        }
        if rp.jacobian.len() != k {
            bad(format!("jacobian has {} rows (expected {k})", rp.jacobian.len()));
        }
        for (r, row) in rp.jacobian.iter().enumerate() {
            if row.len() != k {
                bad(format!("jacobian row {r} has {} columns (expected {k})", row.len()));
            }
        }
        let mut seen_sd: HashSet<(usize, usize, usize)> = HashSet::with_capacity(rp.second_derivatives.len());
        for sd in &rp.second_derivatives {
            if sd.row >= k || sd.col >= k || sd.wrt >= k {
                bad(format!(
                    "second_derivative ({},{},{}) out of range (arity {k})",
                    sd.row, sd.col, sd.wrt
                ));
            }
            if sd.col > sd.wrt {
                bad(format!(
                    "second_derivative ({},{},{}) violates col <= wrt",
                    sd.row, sd.col, sd.wrt
                ));
            }
            if !seen_sd.insert((sd.row, sd.col, sd.wrt)) {
                bad(format!("duplicate second_derivative ({},{},{})", sd.row, sd.col, sd.wrt));
            }
        }
        let n_to_shared = rp.to_model_shared.len();
        for (i, e) in rp.to_model_shared.iter().enumerate() {
            check_map_expr(&rp.name, &format!("to_model_shared[{i}]"), e, k, i, ctx.const_names, errors);
        }
        let n_from_shared = rp.from_model_shared.len();
        for (i, e) in rp.from_model_shared.iter().enumerate() {
            check_map_expr(&rp.name, &format!("from_model_shared[{i}]"), e, k, i, ctx.const_names, errors);
        }
        for (i, e) in rp.to_model.iter().enumerate() {
            check_map_expr(&rp.name, &format!("to_model[{i}]"), e, k, n_to_shared, ctx.const_names, errors);
        }
        for (i, e) in rp.from_model.iter().enumerate() {
            check_map_expr(&rp.name, &format!("from_model[{i}]"), e, k, n_from_shared, ctx.const_names, errors);
        }
        for (r, row) in rp.jacobian.iter().enumerate() {
            for (c, d) in row.iter().enumerate() {
                if let MapDerivative::Expr(e) = d {
                    check_map_expr(&rp.name, &format!("jacobian[{r}][{c}]"), e, k, n_to_shared, ctx.const_names, errors);
                }
            }
        }
        for sd in &rp.second_derivatives {
            if let MapSecondDerivEntry::Expr(e) = &sd.deriv {
                check_map_expr(
                    &rp.name,
                    &format!("second_derivative({},{},{})", sd.row, sd.col, sd.wrt),
                    e,
                    k,
                    n_to_shared,
                    ctx.const_names,
                    errors,
                );
            }
        }
    }
}

fn check_noise_processes(model: &Model, ctx: &RefCtx<'_>, errors: &mut Vec<ValidationError>) {
    use crate::parameter::ParamKind;
    use crate::table::{CellCount, ExternalTable, Table, TableValues};
    use crate::transition::{NoiseAxis, NoiseProcess, VarianceAllocation};

    let binding_map: std::collections::HashMap<&str, &Expr> = model
        .bindings
        .iter()
        .chain(model.per_eval_bindings.iter())
        .map(|b| (b.name.as_str(), &b.expr))
        .collect();
    let table_map: std::collections::HashMap<&str, &Table> =
        model.tables.iter().map(|t| (t.name.as_str(), t)).collect();
    let strat_dims: Option<std::collections::HashMap<&str, &[String]>> = model
        .model_structure
        .as_ref()
        .map(|ms| ms.dimensions.iter().map(|d| (d.name.as_str(), d.values.as_slice())).collect());

    let check_axis = |proc_name: &str,
                      kind: &str,
                      ax: &NoiseAxis,
                      errors: &mut Vec<ValidationError>| {
        if ax.levels.is_empty() {
            errors.push(ValidationError::MalformedNoiseProcess {
                process: proc_name.to_string(),
                reason: format!("{kind} axis '{}' (dim '{}') has no levels", ax.label, ax.dim),
            });
            return;
        }
        let mut seen: HashSet<&str> = HashSet::with_capacity(ax.levels.len());
        for lv in &ax.levels {
            if !seen.insert(lv.as_str()) {
                errors.push(ValidationError::MalformedNoiseProcess {
                    process: proc_name.to_string(),
                    reason: format!("{kind} axis '{}' repeats level '{lv}'", ax.label),
                });
            }
        }
        if let Some(ds) = &strat_dims {
            if let Some(strat_lv) = ds.get(ax.dim.as_str()) {
                if *strat_lv != ax.levels.as_slice() {
                    errors.push(ValidationError::MalformedNoiseProcess {
                        process: proc_name.to_string(),
                        reason: format!(
                            "{kind} axis '{}' levels do not match dimension '{}'",
                            ax.label, ax.dim
                        ),
                    });
                }
            }
        }
    };

    let check_table_axes = |proc_name: &str,
                            tname: &str,
                            t: &Table,
                            output_axes: &[NoiseAxis],
                            component_axis: Option<&NoiseAxis>,
                            errors: &mut Vec<ValidationError>| {
        let k = output_axes.len();
        if t.axes.len() != k + 1 {
            errors.push(ValidationError::MalformedNoiseProcess {
                process: proc_name.to_string(),
                reason: format!(
                    "allocation table '{tname}' has rank {} (expected {})",
                    t.axes.len(),
                    k + 1
                ),
            });
            return;
        }
        for (idx, (na, ta)) in output_axes.iter().zip(t.axes.iter()).enumerate() {
            if ta.dim != na.dim || ta.levels != na.levels {
                errors.push(ValidationError::MalformedNoiseProcess {
                    process: proc_name.to_string(),
                    reason: format!(
                        "allocation table '{tname}' axis {idx} has dimension '{}' (expected '{}' with matching levels)",
                        ta.dim, na.dim
                    ),
                });
            }
        }
        if let Some(cax) = component_axis {
            let comp_ta = &t.axes[k];
            if comp_ta.dim != cax.dim || comp_ta.levels != cax.levels {
                errors.push(ValidationError::MalformedNoiseProcess {
                    process: proc_name.to_string(),
                    reason: format!(
                        "allocation table '{tname}' trailing axis ('{}') does not match component_axis ('{}')",
                        comp_ta.dim, cax.dim
                    ),
                });
            }
        }
    };

    for np in &model.noise_processes {
        match np {
            NoiseProcess::IndependentGamma { sigma_sq, .. } => {
                check_expr(sigma_sq, ctx, false, errors);
            }
            NoiseProcess::JointGamma {
                name,
                output_axes,
                outputs,
                component_axis,
                source_table,
                sigma_sq,
                allocation,
            } => {
                check_expr(sigma_sq, ctx, false, errors);
                let mut visited = HashSet::new();
                if let Some(what) = first_disallowed_joint_dep(sigma_sq, &binding_map, &mut visited) {
                    errors.push(ValidationError::MalformedNoiseProcess {
                        process: name.clone(),
                        reason: format!(
                            "intensity depends on {what} (only constants and parameters are allowed)"
                        ),
                    });
                }
                if output_axes.is_empty() {
                    errors.push(ValidationError::MalformedNoiseProcess {
                        process: name.clone(),
                        reason: "has no output_axes".into(),
                    });
                } else {
                    for ax in output_axes {
                        check_axis(name, "output", ax, errors);
                    }
                    if output_axes.iter().all(|a| !a.levels.is_empty()) {
                        let expected_outputs: Vec<String> = cartesian_levels(output_axes)
                            .into_iter()
                            .map(|combo| format!("{name}_{}", combo.join("_")))
                            .collect();
                        if outputs.len() != expected_outputs.len() {
                            errors.push(ValidationError::MalformedNoiseProcess {
                                process: name.clone(),
                                reason: format!(
                                    "has {} outputs (expected {} from output_axes)",
                                    outputs.len(),
                                    expected_outputs.len()
                                ),
                            });
                        } else if *outputs != expected_outputs {
                            errors.push(ValidationError::MalformedNoiseProcess {
                                process: name.clone(),
                                reason: "outputs do not match row-major expansion of output_axes".into(),
                            });
                        }
                    }
                }
                if let Some(cax) = component_axis {
                    check_axis(name, "component", cax, errors);
                }
                let n_out = outputs.len();
                match allocation {
                    VarianceAllocation::Components { components } => {
                        let mut seen_comp: HashSet<&str> = HashSet::with_capacity(components.len());
                        for c in components {
                            if !seen_comp.insert(c.name.as_str()) {
                                errors.push(ValidationError::MalformedNoiseProcess {
                                    process: name.clone(),
                                    reason: format!("repeats component name '{}'", c.name),
                                });
                            }
                            check_expr(&c.fraction, ctx, false, errors);
                            visited.clear();
                            if let Some(what) =
                                first_disallowed_joint_dep(&c.fraction, &binding_map, &mut visited)
                            {
                                errors.push(ValidationError::MalformedNoiseProcess {
                                    process: name.clone(),
                                    reason: format!(
                                        "component '{}' fraction depends on {what} (only constants and parameters are allowed)",
                                        c.name
                                    ),
                                });
                            }
                            let mut prev: Option<usize> = None;
                            for &idx in &c.consumers {
                                if idx >= n_out {
                                    errors.push(ValidationError::MalformedNoiseProcess {
                                        process: name.clone(),
                                        reason: format!(
                                            "component '{}' has out-of-range consumer index {idx} (n_outputs = {n_out})",
                                            c.name
                                        ),
                                    });
                                } else if let Some(p) = prev {
                                    if idx <= p {
                                        errors.push(ValidationError::MalformedNoiseProcess {
                                            process: name.clone(),
                                            reason: format!(
                                                "component '{}' consumers must be strictly increasing (got {idx} after {p})",
                                                c.name
                                            ),
                                        });
                                    }
                                }
                                prev = Some(idx);
                            }
                        }
                        if let Some(cax) = component_axis {
                            let names_match = components.len() == cax.levels.len()
                                && components.iter().zip(cax.levels.iter()).all(|(c, l)| &c.name == l);
                            if !names_match {
                                errors.push(ValidationError::MalformedNoiseProcess {
                                    process: name.clone(),
                                    reason: format!(
                                        "component names do not match component_axis '{}' levels",
                                        cax.dim
                                    ),
                                });
                            }
                        }
                    }
                    VarianceAllocation::ExternalTable { table } => match table_map.get(table.as_str()) {
                        None => errors.push(ValidationError::MalformedNoiseProcess {
                            process: name.clone(),
                            reason: format!("external allocation references unknown table '{table}'"),
                        }),
                        Some(t) => {
                            if t.kind != ParamKind::Probability {
                                errors.push(ValidationError::MalformedNoiseProcess {
                                    process: name.clone(),
                                    reason: format!(
                                        "external allocation table '{table}' has kind '{}' (expected 'probability')",
                                        t.kind
                                    ),
                                });
                            }
                            match &t.values {
                                TableValues::Scalars(_)
                                | TableValues::External(ExternalTable { cell: CellCount::One, .. }) => {}
                                TableValues::Lists { .. }
                                | TableValues::External(ExternalTable { cell: CellCount::Many, .. }) => {
                                    errors.push(ValidationError::MalformedNoiseProcess {
                                        process: name.clone(),
                                        reason: format!(
                                            "external allocation table '{table}' must hold scalar cells, not lists"
                                        ),
                                    });
                                }
                            }
                            check_table_axes(name, table, t, output_axes, component_axis.as_ref(), errors);
                        }
                    },
                }
                if let Some(tname) = source_table {
                    match table_map.get(tname.as_str()) {
                        None => errors.push(ValidationError::MalformedNoiseProcess {
                            process: name.clone(),
                            reason: format!("source_table references unknown table '{tname}'"),
                        }),
                        Some(t) => {
                            check_table_axes(name, tname, t, output_axes, component_axis.as_ref(), errors);
                        }
                    }
                }
            }
        }
    }
}

struct RefCtx<'a> {
    comp_names:  &'a HashSet<&'a str>,
    param_names: &'a HashSet<&'a str>,
    const_names: &'a HashSet<&'a str>,
    table_names: &'a HashSet<&'a str>,
    list_tables: &'a HashSet<&'a str>,
    /// Inline scalar table name → linear length, for constant-index
    /// range checks. External tables are absent (length not static).
    table_lens:  &'a std::collections::HashMap<&'a str, usize>,
    tf_names:    &'a HashSet<&'a str>,
}

fn check_expr(expr: &Expr, ctx: &RefCtx<'_>, allow_projected: bool, errors: &mut Vec<ValidationError>) {
    match expr {
        Expr::Const(_) | Expr::UnitLiteral(_) | Expr::Time(_) | Expr::Dt(_) => {}
        Expr::Projected(_) => {
            // Allow in likelihood context; validate at call-site via allow_projected
            // (we pass allow_projected=true from check_likelihood_exprs)
            if !allow_projected {
                // We don't emit an error here currently; the schema validator handles it.
            }
        }
        Expr::Param(p) => {
            if !ctx.param_names.contains(p.param.as_str()) {
                errors.push(ValidationError::UnknownParameter(p.param.clone()));
            }
        }
        Expr::ConstRef(c) => {
            if !ctx.const_names.contains(c.const_ref.as_str()) {
                errors.push(ValidationError::UnknownConstant(c.const_ref.clone()));
            }
        }
        Expr::Pop(p) => {
            if !ctx.comp_names.contains(p.pop.as_str()) {
                errors.push(ValidationError::UnknownCompartment(p.pop.clone()));
            }
        }
        Expr::PopSum(ps) => {
            for name in &ps.pop_sum {
                if !ctx.comp_names.contains(name.as_str()) {
                    errors.push(ValidationError::UnknownCompartment(name.clone()));
                }
            }
        }
        Expr::BinOp(w) => {
            check_expr(&w.bin_op.left,  ctx, allow_projected, errors);
            check_expr(&w.bin_op.right, ctx, allow_projected, errors);
        }
        Expr::UnOp(w) => {
            check_expr(&w.un_op.arg, ctx, allow_projected, errors);
        }
        Expr::Cond(w) => {
            check_expr(&w.cond.pred,  ctx, allow_projected, errors);
            check_expr(&w.cond.then,  ctx, allow_projected, errors);
            check_expr(&w.cond.else_, ctx, allow_projected, errors);
        }
        Expr::TimeFunc(w) => {
            if !ctx.tf_names.contains(w.time_func.name.as_str()) {
                errors.push(ValidationError::UnknownTimeFunction(w.time_func.name.clone()));
            }
        }
        // `check_expr` walks model expressions, never gradient maps (see
        // `check_gradient_forcing_basis`), so a basis node here is misplaced.
        Expr::ForcingBasis(w) => errors.push(ValidationError::ForcingBasisOutsideGradient {
            forcing: w.forcing_basis.name.clone(),
            index: w.forcing_basis.index,
        }),
        Expr::TableLookup(w) => {
            if !ctx.table_names.contains(w.table_lookup.table.as_str()) {
                errors.push(ValidationError::UnknownTable(w.table_lookup.table.clone()));
            } else if ctx.list_tables.contains(w.table_lookup.table.as_str()) {
                errors.push(ValidationError::MalformedTable {
                    table: w.table_lookup.table.clone(),
                    reason: "is a list table and cannot be targeted by TableLookup".into(),
                });
            }
            // Arity check: the IR table is rank-1 — the OCaml compiler pre-flattens any
            // multi-dimensional table to a single linear index, and the
            // runtime evaluator rejects any other count (propensity.rs /
            // resolved_expr.rs). A lookup carrying ≠1 index is malformed IR; we
            // reject it here at the contract boundary rather than deferring to a
            // runtime eval error. This is an item-count (arity) check, NOT an
            // out-of-range linear-index check — the runtime already rejects a
            // fully out-of-range index via OobPolicy::Error.
            if w.table_lookup.indices.len() != 1 {
                errors.push(ValidationError::TableLookupArity {
                    table: w.table_lookup.table.clone(),
                    got: w.table_lookup.indices.len(),
                });
            }
            // For a compile-time-constant index against an Inline table, the
            // out-of-range condition is known here, so it is rejected with a
            // named diagnostic instead of a runtime SimError. The runtime
            // floors a fractional index before
            // bounds-checking (`raw.floor() as i64`, resolved_expr.rs /
            // propensity.rs), so mirror that flooring exactly to report the
            // same index the runtime would. A non-constant (state/param-
            // dependent) index is not statically range-checkable, so it is left
            // to the runtime, which returns a SimError.
            if let (Some(&len), [Expr::Const(c)]) =
                (ctx.table_lens.get(w.table_lookup.table.as_str()), w.table_lookup.indices.as_slice())
            {
                // `floor() as i64` matches the runtime; finite by construction
                // here (a literal Const). Skip non-finite literals — they are a
                // separate domain concern, not a linear-index range error.
                if c.value.is_finite() {
                    let idx = c.value.floor() as i64;
                    if idx < 0 || idx >= len as i64 {
                        errors.push(ValidationError::TableLookupConstantIndexOutOfRange {
                            table: w.table_lookup.table.clone(),
                            index: idx,
                            len,
                        });
                    }
                }
            }
            for idx in &w.table_lookup.indices {
                check_expr(idx, ctx, allow_projected, errors);
            }
        }
        Expr::UncheckedDim(w) => {
            // Recurse into the inner expression for name-resolution
            // checks — the escape only affects dim-check, not name
            // resolution.
            check_expr(&w.unchecked_dim.inner, ctx, allow_projected, errors);
        }
        Expr::Reduce(w) => {
            for t in &w.reduce {
                check_expr(t, ctx, allow_projected, errors);
            }
        }
        // Leaf: binding-name resolution happens at CompiledModel::new (binding_index).
        Expr::BindingRef(_) => {}
        // Leaf; per-eval-name resolution happens at CompiledModel::new
        // (per_eval_index), which errors on an unknown name.
        Expr::PerEvalRef(_) => {}
        // Leaf: a per-observation aux data column reference. Like `Projected`,
        // it is only meaningful inside a likelihood; the binder resolves the
        // name against the stream's declared aux columns at load. No
        // model-name resolution applies here.
        Expr::ObsColumnRef(_) => {}
        // Leaf: a stream-local accumulated flow binding reference. Scoped
        // checked by `check_obs_flow_refs_in_stream` per observation stream.
        Expr::ObsFlowRef(_) => {}
        // Leaf, and one the resolver has already substituted away by the
        // time a model is validated on a data-bearing path. Nothing to
        // name-resolve; `CompiledModel::new` is the guard that refuses a model
        // still carrying one.
        Expr::ObsAnchor(_) => {}
    }
}

fn check_obs_flow_refs_in_stream(
    expr: &Expr,
    obs_name: &str,
    allowed: &std::collections::HashSet<&str>,
    errors: &mut Vec<ValidationError>,
) {
    match expr {
        Expr::ObsFlowRef(w) => {
            if !allowed.contains(w.obs_flow_ref.as_str()) {
                errors.push(ValidationError::MalformedFlowBindings {
                    obs: obs_name.to_string(),
                    reason: format!(
                        "references undeclared or disallowed flow binding '{}'",
                        w.obs_flow_ref
                    ),
                });
            }
        }
        Expr::BinOp(w) => {
            check_obs_flow_refs_in_stream(&w.bin_op.left, obs_name, allowed, errors);
            check_obs_flow_refs_in_stream(&w.bin_op.right, obs_name, allowed, errors);
        }
        Expr::UnOp(w) => check_obs_flow_refs_in_stream(&w.un_op.arg, obs_name, allowed, errors),
        Expr::Cond(w) => {
            check_obs_flow_refs_in_stream(&w.cond.pred, obs_name, allowed, errors);
            check_obs_flow_refs_in_stream(&w.cond.then, obs_name, allowed, errors);
            check_obs_flow_refs_in_stream(&w.cond.else_, obs_name, allowed, errors);
        }
        Expr::TableLookup(w) => {
            for idx in &w.table_lookup.indices {
                check_obs_flow_refs_in_stream(idx, obs_name, allowed, errors);
            }
        }
        Expr::UncheckedDim(w) => {
            check_obs_flow_refs_in_stream(&w.unchecked_dim.inner, obs_name, allowed, errors);
        }
        Expr::Reduce(w) => {
            for t in &w.reduce {
                check_obs_flow_refs_in_stream(t, obs_name, allowed, errors);
            }
        }
        Expr::Const(_)
        | Expr::UnitLiteral(_)
        | Expr::Param(_)
        | Expr::ConstRef(_)
        | Expr::Pop(_)
        | Expr::PopSum(_)
        | Expr::Time(_)
        | Expr::Dt(_)
        | Expr::TimeFunc(_)
        | Expr::ForcingBasis(_)
        | Expr::Projected(_)
        | Expr::BindingRef(_)
        | Expr::PerEvalRef(_)
        | Expr::ObsColumnRef(_)
        | Expr::ObsAnchor(_) => {}
    }
}

fn expr_mentions_projected(expr: &Expr) -> bool {
    match expr {
        Expr::Projected(_) => true,
        Expr::BinOp(w) => {
            expr_mentions_projected(&w.bin_op.left) || expr_mentions_projected(&w.bin_op.right)
        }
        Expr::UnOp(w) => expr_mentions_projected(&w.un_op.arg),
        Expr::Cond(w) => {
            expr_mentions_projected(&w.cond.pred)
                || expr_mentions_projected(&w.cond.then)
                || expr_mentions_projected(&w.cond.else_)
        }
        Expr::TableLookup(w) => w.table_lookup.indices.iter().any(expr_mentions_projected),
        Expr::UncheckedDim(w) => expr_mentions_projected(&w.unchecked_dim.inner),
        Expr::Reduce(w) => w.reduce.iter().any(expr_mentions_projected),
        Expr::Const(_)
        | Expr::UnitLiteral(_)
        | Expr::Param(_)
        | Expr::ConstRef(_)
        | Expr::Pop(_)
        | Expr::PopSum(_)
        | Expr::Time(_)
        | Expr::Dt(_)
        | Expr::TimeFunc(_)
        | Expr::ForcingBasis(_)
        | Expr::BindingRef(_)
        | Expr::PerEvalRef(_)
        | Expr::ObsColumnRef(_)
        | Expr::ObsFlowRef(_)
        | Expr::ObsAnchor(_) => false,
    }
}

fn check_likelihood_exprs(
    likelihood: &crate::observation::Likelihood,
    ctx: &RefCtx<'_>,
    errors: &mut Vec<ValidationError>,
) {
    use crate::observation::Likelihood;
    match likelihood {
        Likelihood::Poisson(l)      => check_expr(&l.rate.expr, ctx, true, errors),
        Likelihood::NegBinomial(l)  => {
            check_expr(&l.mean.expr, ctx, true, errors);
            check_expr(&l.dispersion.expr, ctx, true, errors);
        }
        Likelihood::Normal(l) => {
            check_expr(&l.mean.expr, ctx, true, errors);
            check_expr(&l.sd.expr,   ctx, true, errors);
        }
        Likelihood::Binomial(l) => {
            check_expr(&l.n, ctx, true, errors);
            check_expr(&l.p.expr, ctx, true, errors);
        }
        Likelihood::BetaBinomial(l) => {
            check_expr(&l.n,     ctx, true, errors);
            check_expr(&l.alpha.expr, ctx, true, errors);
            check_expr(&l.beta.expr,  ctx, true, errors);
        }
        Likelihood::Beta(l) => {
            check_expr(&l.mean.expr, ctx, true, errors);
            check_expr(&l.concentration.expr, ctx, true, errors);
        }
        Likelihood::Bernoulli(l) => {
            check_expr(&l.p.expr, ctx, true, errors);
        }
        Likelihood::ZeroInflatedNegBinomial(l) => {
            check_expr(&l.mean.expr, ctx, true, errors);
            check_expr(&l.dispersion.expr, ctx, true, errors);
            check_expr(&l.pi.expr, ctx, true, errors);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parameter::{
        ParamValue, Parameter, PriorDist, NormalPrior, PriorSpec,
        HierarchicalKind, HierarchicalPrior,
    };

    /// An estimated parameter with the given prior spec.
    fn param_estimated(name: &str, prior: PriorSpec) -> Parameter {
        Parameter {
            name: name.into(),
            value: ParamValue::Estimated {
                init: None, bounds: None, prior,
            },
            param_kind: None,
            param_dim:  None,
        }
    }

    fn load_sir() -> Model {
        let s = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"), "/../../../ir/golden/sir_basic.ir.json"))
            .expect("read sir_basic.ir.json");
        // The envelope-aware deserializer.
        crate::from_str(&s).expect("parse sir_basic")
    }

    #[test]
    fn only_prior_is_accepted() {
        let mut m = load_sir();
        m.parameters.push(param_estimated("beta_extra",
            PriorSpec::Dist(PriorDist::Normal(NormalPrior { mean: 0.0, sd: 1.0 }))));
        validate(&m).expect("a single-level prior must validate");
    }

    #[test]
    fn only_hierarchical_is_accepted() {
        let mut m = load_sir();
        m.parameters.push(param_estimated("beta_extra",
            PriorSpec::Hierarchical(HierarchicalPrior {
                kind: HierarchicalKind::Normal,
                args: Default::default(),
                pool_over: "".into(),
            })));
        validate(&m).expect("a hierarchical prior must validate");
    }

    // ── gh#123: reference checks for intervention/event targets, balance,
    //    init keys, and table-lookup arity ──────────────────────────────────

    use crate::intervention::{
        Action, FractionTransfer, Intervention, InterventionSchedule, SetAction,
    };
    use crate::model::{BalanceSpec, Dimension, InitialConditions, ModelStructure};
    use crate::expr::{Expr, TableLookupExpr, TableLookupWrap};
    use crate::parameter::ParamKind;
    use crate::table::{OobPolicy, Table, TableAxis, TableValues};

    fn add_two_cell_table(m: &mut Model, name: &str) {
        let dim = Dimension { name: "d".into(), values: vec!["a".into(), "b".into()] };
        match &mut m.model_structure {
            Some(ms) => {
                if !ms.dimensions.iter().any(|d| d.name == "d") {
                    ms.dimensions.push(dim);
                }
            }
            None => {
                m.model_structure = Some(ModelStructure {
                    dimensions: vec![dim],
                    compartment_dims: Default::default(),
                    base_compartments: vec![],
                    transmission_transitions: vec![],
                    infectious_compartments: vec![],
                });
            }
        }
        m.tables.push(Table {
            name: name.into(),
            axes: vec![TableAxis {
                label: "d".into(),
                dim: "d".into(),
                levels: vec!["a".into(), "b".into()],
            }],
            kind: ParamKind::Real,
            values: TableValues::Scalars(vec![Expr::const_(1.0), Expr::const_(2.0)]),
            out_of_bounds: OobPolicy::Error,
        });
    }

    /// (1a) An intervention `set`/`add` action whose target compartment does
    /// not exist must be rejected. The runtime would otherwise silently no-op
    /// or panic on an out-of-range index (gh#123).
    #[test]
    fn intervention_set_target_unknown_compartment_is_rejected() {
        let mut m = load_sir();
        m.interventions.push(Intervention {
            name: "shock".into(),
            base_name: None,
            fire: crate::intervention::FireSource::Scheduled(InterventionSchedule::AtTimes(vec![10.0])),
            actions: vec![Action::Set(SetAction {
                compartment: "Q".into(), // not declared (model has S, I, R)
                value: Expr::const_(0.0),
                value_grad: Default::default(),
            })],
            kind: crate::intervention::InterventionKind::Scenario,
            schedule_sources: vec![],
        });
        let errs = validate(&m).expect_err("must reject intervention targeting unknown 'Q'");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::UnknownCompartmentInIntervention { intervention, compartment }
                    if intervention == "shock" && compartment == "Q")),
            "expected UnknownCompartmentInIntervention for 'shock'/'Q', got: {:?}", errs);
    }

    /// (1b) An event (always_active intervention) `transfer` action whose
    /// `dst` does not exist must be rejected — events fire every substep, so a
    /// dangling target is a hard model bug.
    #[test]
    fn event_transfer_dst_unknown_compartment_is_rejected() {
        let mut m = load_sir();
        m.interventions.push(Intervention {
            name: "import".into(),
            base_name: None,
            fire: crate::intervention::FireSource::Scheduled(InterventionSchedule::AtTimes(vec![1.0])),
            actions: vec![Action::FractionTransfer(FractionTransfer {
                src: "S".into(),         // declared
                dst: Some("Nowhere".into()),   // not declared
                fraction: Expr::const_(0.1),
                fraction_grad: Default::default(),
            })],
            kind: crate::intervention::InterventionKind::Event,
            schedule_sources: vec![],
        });
        let errs = validate(&m).expect_err("must reject transfer to unknown 'Nowhere'");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::UnknownCompartmentInIntervention { intervention, compartment }
                    if intervention == "import" && compartment == "Nowhere")),
            "expected UnknownCompartmentInIntervention for 'import'/'Nowhere', got: {:?}", errs);
    }

    /// A grouped transfer must list at least two pairs, each source cell once,
    /// in declared compartments of one representation. Each is refused with
    /// its reason; a well-formed one passes.
    #[test]
    fn grouped_transfer_shape_is_validated() {
        use crate::intervention::{GroupedAmount, GroupedTransfer};
        let with_pairs = |pairs: &[(&str, &str)]| {
            let mut m = load_sir();
            m.interventions.push(Intervention {
                name: "move".into(),
                base_name: None,
                fire: crate::intervention::FireSource::Scheduled(InterventionSchedule::AtTimes(vec![1.0])),
                actions: vec![Action::GroupedTransfer(GroupedTransfer {
                    pairs: pairs.iter().map(|(s, d)| ((*s).to_string(), Some((*d).to_string()))).collect(),
                    amount: GroupedAmount::Fraction {
                        fraction: Expr::const_(0.1),
                        fraction_grad: Default::default(),
                    },
                })],
                kind: crate::intervention::InterventionKind::Event,
                schedule_sources: vec![],
            });
            m
        };
        let reasons = |m: &Model| -> Vec<String> {
            match validate(m) {
                Ok(()) => vec![],
                Err(errs) => errs.iter().map(|e| e.to_string()).collect(),
            }
        };
        assert_eq!(reasons(&with_pairs(&[("S", "R"), ("I", "R")])), Vec::<String>::new());
        let one = reasons(&with_pairs(&[("S", "R")]));
        assert!(one.iter().any(|e| e.contains("'move' lists fewer than two")), "{one:?}");
        let dup = reasons(&with_pairs(&[("S", "R"), ("S", "I")]));
        assert!(dup.iter().any(|e| e.contains("lists the source cell 'S' more than once")), "{dup:?}");
        let unknown = with_pairs(&[("S", "R"), ("I", "Nowhere")]);
        let errs = validate(&unknown).expect_err("an undeclared destination");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::UnknownCompartmentInIntervention { intervention, compartment }
                    if intervention == "move" && compartment == "Nowhere")),
            "{errs:?}");
        let mut mixed = with_pairs(&[("S", "R"), ("I", "R")]);
        mixed.compartments.iter_mut().find(|c| c.name == "I").unwrap().kind =
            CompartmentKind::Real;
        let mixed = reasons(&mixed);
        assert!(mixed.iter().any(|e| e.contains("mixes integer and real compartments")), "{mixed:?}");
    }

    /// (2) A balance constraint whose target compartment does not exist must be
    /// rejected. The runtime overwrites the target each substep; a dangling
    /// target silently does nothing.
    #[test]
    fn balance_target_unknown_compartment_is_rejected() {
        let mut m = load_sir();
        m.balance = Some(BalanceSpec {
            target: "Residual".into(), // not declared
            expr: Expr::const_(0.0),
        });
        let errs = validate(&m).expect_err("must reject balance targeting unknown 'Residual'");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::UnknownCompartmentInBalance(c) if c == "Residual")),
            "expected UnknownCompartmentInBalance for 'Residual', got: {:?}", errs);
    }

    /// (3) gh#114 Rust-side: an initial-condition key that does not resolve to
    /// a declared (expanded) compartment must be rejected. A stratified model
    /// can otherwise carry an init value for nonexistent `S` while the real
    /// cells default to zero — a plausible-but-wrong epidemic.
    #[test]
    fn init_key_unknown_compartment_is_rejected() {
        let mut m = load_sir();
        // sir_basic's init is keyed on S/I; add a dangling key.
        m.initial_conditions.0.insert(
            "S_ghost".into(),
            crate::model::InitSpec::Deterministic(Expr::const_(0.0)),
        );
        let errs = validate(&m).expect_err("must reject init key for unknown 'S_ghost'");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::UnknownCompartmentInInitialConditions(c) if c == "S_ghost")),
            "expected UnknownCompartmentInInitialConditions for 'S_ghost', got: {:?}", errs);
    }

    /// gh#733 / E515. An init entry may read another compartment's initial
    /// value, so the entries are evaluated in dependency order. `S = I + 1`
    /// beside `I = S - 1` has no order to evaluate in — every candidate reads a
    /// compartment that has not been built yet. Reject it at the contract
    /// boundary; the alternative is picking an arbitrary order and reporting a
    /// number that depends on it.
    #[test]
    fn init_dependency_cycle_is_rejected_and_the_message_names_the_cycle() {
        use crate::model::InitSpec;
        let mut m = load_sir();
        m.initial_conditions.0.insert(
            "S".into(),
            InitSpec::Deterministic(Expr::bin_op(
                crate::expr::BinOp::Add, Expr::pop("I"), Expr::const_(1.0))),
        );
        m.initial_conditions.0.insert(
            "I".into(),
            InitSpec::Deterministic(Expr::bin_op(
                crate::expr::BinOp::Sub, Expr::pop("S"), Expr::const_(1.0))),
        );
        let errs = validate(&m).expect_err("must reject a cyclic init block");
        let cycle = errs.iter().find_map(|e| match e {
            ValidationError::InitialConditionCycle(c) => Some(c),
            _ => None,
        }).unwrap_or_else(|| panic!("expected InitialConditionCycle, got: {errs:?}"));
        assert_eq!(
            cycle.iter().collect::<std::collections::HashSet<_>>(),
            ["S".to_string(), "I".to_string()].iter().collect(),
            "the cycle must name both entries on it, got {cycle:?}"
        );

        // The rendered message is what a modeller reads, so pin its text: it
        // must close the loop (`S -> I -> S`) rather than list two names and
        // leave the reader to work out which reads which.
        let msg = format!("{}", ValidationError::InitialConditionCycle(
            vec!["S".into(), "I".into()]));
        assert!(
            msg.contains("initial conditions reference each other in a cycle: S -> I -> S"),
            "message must render the closed cycle; got: {msg}"
        );
        assert!(
            msg.contains("a chain, not a loop"),
            "message must say what a valid init block looks like; got: {msg}"
        );
    }

    /// Non-vacuity for the test above: the same shape WITHOUT the back edge —
    /// `S = I + 1` with `I` a literal — is a legal chain and must validate.
    /// Without this, a validator that rejected every compartment reference in
    /// an init RHS would pass the cycle test for the wrong reason.
    #[test]
    fn an_init_chain_without_a_back_edge_validates() {
        use crate::model::InitSpec;
        let mut m = load_sir();
        m.initial_conditions.0.insert(
            "S".into(),
            InitSpec::Deterministic(Expr::bin_op(
                crate::expr::BinOp::Add, Expr::pop("I"), Expr::const_(1.0))),
        );
        m.initial_conditions.0.insert("I".into(), InitSpec::Deterministic(Expr::const_(10.0)));
        validate(&m).expect("a chain of init references is legal");
    }

    /// (4) A table-lookup whose index ARITY differs from the IR table's rank
    /// (1, since the compiler pre-flattens multi-dim tables to a single linear
    /// index) must be rejected by validation, not deferred to a runtime eval
    /// error. This is the arity check, NOT an out-of-range linear index (the
    /// runtime already rejects out-of-range via OobPolicy::Error).
    #[test]
    fn table_lookup_wrong_arity_is_rejected() {
        let mut m = load_sir();
        add_two_cell_table(&mut m, "kernel");
        // A two-index lookup against the rank-1 IR table: wrong arity.
        let two_index_lookup = Expr::TableLookup(TableLookupWrap {
            table_lookup: TableLookupExpr {
                table: "kernel".into(),
                indices: vec![Expr::const_(0.0), Expr::const_(1.0)],
            },
        });
        // Plant the lookup in a transition rate (a checked Expr location).
        m.transitions[0].rate = two_index_lookup;
        let errs = validate(&m).expect_err("must reject 2-index lookup against rank-1 table");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::TableLookupArity { table, got } if table == "kernel" && *got == 2)),
            "expected TableLookupArity for 'kernel' got=2, got: {:?}", errs);
    }

    /// Negative control for arity: a correct single-index lookup must validate.
    #[test]
    fn table_lookup_single_index_is_accepted() {
        let mut m = load_sir();
        add_two_cell_table(&mut m, "kernel");
        m.transitions[0].rate = Expr::TableLookup(TableLookupWrap {
            table_lookup: TableLookupExpr {
                table: "kernel".into(),
                indices: vec![Expr::const_(0.0)],
            },
        });
        validate(&m).expect("single-index lookup against rank-1 table must validate");
    }

    // ── gh#127 (#12): constant out-of-range table index rejected at validate ──
    //
    // The runtime fast evaluator (resolved_expr.rs) panicked on an out-of-range
    // table index under OobPolicy::Error. For a COMPILE-TIME-CONSTANT index the
    // out-of-range condition is knowable at validate time, so reject it here —
    // a named diagnostic (table + bad index + size) rather than a deferred
    // runtime crash. The non-constant (state/param-dependent) case is handled
    // at eval time (returns a SimError, never a panic).

    /// A constant index past the end of an Inline table must be rejected by
    /// validate(), naming the table, the index, and the table size.
    #[test]
    fn table_lookup_constant_index_above_range_is_rejected() {
        let mut m = load_sir();
        add_two_cell_table(&mut m, "kernel");
        // index 5 is out of range for a 2-cell table.
        m.transitions[0].rate = Expr::TableLookup(TableLookupWrap {
            table_lookup: TableLookupExpr {
                table: "kernel".into(),
                indices: vec![Expr::const_(5.0)],
            },
        });
        let errs = validate(&m).expect_err("must reject constant index 5 against 2-cell table");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::TableLookupConstantIndexOutOfRange { table, index, len }
                    if table == "kernel" && *index == 5 && *len == 2)),
            "expected TableLookupConstantIndexOutOfRange for 'kernel' index=5 len=2, got: {:?}", errs);
    }

    /// A negative constant index must be rejected — the runtime floors to a
    /// negative i64, which is out of range for any table.
    #[test]
    fn table_lookup_constant_index_negative_is_rejected() {
        let mut m = load_sir();
        add_two_cell_table(&mut m, "kernel");
        m.transitions[0].rate = Expr::TableLookup(TableLookupWrap {
            table_lookup: TableLookupExpr {
                table: "kernel".into(),
                indices: vec![Expr::const_(-1.0)],
            },
        });
        let errs = validate(&m).expect_err("must reject constant index -1");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::TableLookupConstantIndexOutOfRange { table, index, len }
                    if table == "kernel" && *index == -1 && *len == 2)),
            "expected TableLookupConstantIndexOutOfRange for 'kernel' index=-1 len=2, got: {:?}", errs);
    }

    /// The runtime floors a fractional index before bounds-checking (`raw.floor()
    /// as i64`). A constant `2.9` against a 2-cell table floors to 2 → out of
    /// range, and must be rejected with the FLOORED index (matching runtime).
    #[test]
    fn table_lookup_constant_fractional_index_uses_floor() {
        let mut m = load_sir();
        add_two_cell_table(&mut m, "kernel");
        m.transitions[0].rate = Expr::TableLookup(TableLookupWrap {
            table_lookup: TableLookupExpr {
                table: "kernel".into(),
                indices: vec![Expr::const_(2.9)],
            },
        });
        let errs = validate(&m).expect_err("must reject constant index 2.9 (floors to 2)");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::TableLookupConstantIndexOutOfRange { table, index, len }
                    if table == "kernel" && *index == 2 && *len == 2)),
            "expected TableLookupConstantIndexOutOfRange for 'kernel' index=2 (floor of 2.9) len=2, got: {:?}", errs);
    }

    /// Negative control: a constant index that IS in range must validate (the
    /// last valid index, len-1, is accepted). Guards against an off-by-one that
    /// would reject the boundary.
    #[test]
    fn table_lookup_constant_index_in_range_is_accepted() {
        let mut m = load_sir();
        add_two_cell_table(&mut m, "kernel");
        m.transitions[0].rate = Expr::TableLookup(TableLookupWrap {
            table_lookup: TableLookupExpr {
                table: "kernel".into(),
                indices: vec![Expr::const_(1.0)], // last valid index for a 2-cell table
            },
        });
        validate(&m).expect("constant index 1 (in range for a 2-cell table) must validate");
    }

    /// Negative control: a NON-constant index (references compartment state)
    /// must NOT be rejected at validate time even if it could be out of range
    /// at runtime — the in-range property is not statically knowable. The
    /// runtime handles it (SimError, not panic).
    #[test]
    fn table_lookup_nonconstant_index_is_not_range_checked() {
        let mut m = load_sir();
        add_two_cell_table(&mut m, "kernel");
        // pop("I") is state-dependent — its value is unknown at validate time.
        m.transitions[0].rate = Expr::TableLookup(TableLookupWrap {
            table_lookup: TableLookupExpr {
                table: "kernel".into(),
                indices: vec![Expr::pop("I")],
            },
        });
        validate(&m).expect("a state-dependent table index must not be statically range-checked");
    }

    /// Negative control: the unmodified sir_basic model (with valid init keys,
    /// no interventions, no balance) must validate.
    #[test]
    fn sir_basic_validates() {
        let m = load_sir();
        validate(&m).expect("sir_basic.ir.json must validate");
    }

    // ── gh#124: explicit initial-condition VALUE domain checks ────────────────
    //
    // The runtime converts an explicit integer init via `*val as i64`
    // (compiled_model.rs), which truncates and saturates: I0=0.6 → 0 silently,
    // I0=-3 → a negative compartment from t=0, I0=NaN → 0, I0=1e20 → i64::MAX.
    // Each is a "model runs but starts in the wrong population" failure. Reject
    // them at the contract boundary instead.

    /// sir_basic's init reads parameters; swap in literal values keyed on the
    /// model's (integer) compartments so the VALUE-domain checks have something
    /// to inspect.
    fn sir_with_explicit_init(s: f64, i: f64, r: f64) -> Model {
        let mut m = load_sir();
        m.initial_conditions = InitialConditions::constants([
            ("S".to_string(), s),
            ("I".to_string(), i),
            ("R".to_string(), r),
        ]);
        m
    }

    /// (124a) A negative explicit init value must be rejected — a negative
    /// compartment from t=0 is never physical (population counts are
    /// nonnegative). Reproduces the `I0 = -3` row of gh#124.
    #[test]
    fn init_value_negative_is_rejected() {
        let m = sir_with_explicit_init(99.0, -3.0, 0.0);
        let errs = validate(&m).expect_err("must reject I0 = -3");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::InitialValueNegative { compartment, value }
                    if compartment == "I" && *value == -3.0)),
            "expected InitialValueNegative for 'I' = -3, got: {:?}", errs);
    }

    /// (124b) A non-finite explicit init value (NaN) must be rejected — it
    /// converts to 0 under `as i64` with no warning. Reproduces the
    /// `I0 = NaN` row of gh#124.
    #[test]
    fn init_value_nan_is_rejected() {
        let m = sir_with_explicit_init(99.0, f64::NAN, 0.0);
        let errs = validate(&m).expect_err("must reject I0 = NaN");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::InitialValueNotFinite { compartment, .. }
                    if compartment == "I")),
            "expected InitialValueNotFinite for 'I' = NaN, got: {:?}", errs);
    }

    /// (124b') A positive-infinity explicit init value must be rejected — it
    /// saturates to i64::MAX under `as i64`. Same NaN/inf class as above.
    #[test]
    fn init_value_inf_is_rejected() {
        let m = sir_with_explicit_init(99.0, f64::INFINITY, 0.0);
        let errs = validate(&m).expect_err("must reject I0 = inf");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::InitialValueNotFinite { compartment, .. }
                    if compartment == "I")),
            "expected InitialValueNotFinite for 'I' = inf, got: {:?}", errs);
    }

    /// (124c) A clearly-fractional explicit init value on an INTEGER
    /// compartment must be rejected, not silently truncated. Reproduces the
    /// `I0 = 0.6` row of gh#124 (which `as i64` truncates to 0).
    #[test]
    fn init_value_fractional_on_integer_compartment_is_rejected() {
        let m = sir_with_explicit_init(99.0, 0.6, 0.0);
        let errs = validate(&m).expect_err("must reject I0 = 0.6 on integer compartment");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::InitialValueNotInteger { compartment, value }
                    if compartment == "I" && *value == 0.6)),
            "expected InitialValueNotInteger for 'I' = 0.6, got: {:?}", errs);
    }

    /// Negative control: integer-valued explicit inits (including a within-
    /// tolerance near-integer like 3.0 + 1e-12) must validate.
    #[test]
    fn init_value_integer_on_integer_compartment_is_accepted() {
        let m = sir_with_explicit_init(99.0, 1.0 + 1e-12, 0.0);
        validate(&m).expect("near-integer init within tolerance must validate");
    }

    /// (124d) A fractional value on a REAL compartment must be accepted — real
    /// compartments may hold fractional (but nonnegative, finite) values.
    #[test]
    fn init_value_fractional_on_real_compartment_is_accepted() {
        let mut m = load_sir();
        // Make R a real compartment with an ODE so the model still validates
        // structurally, then give it a fractional init.
        for c in &mut m.compartments {
            if c.name == "R" {
                c.kind = CompartmentKind::Real;
            }
        }
        m.ode_equations.push(crate::ode_equation::OdeEquation {
            compartment: "R".into(),
            derivative: Expr::const_(0.0),
        });
        // R, now a real compartment, may not appear in integer stoichiometry;
        // drop any stoichiometry entry naming R so the
        // RealCompartmentInStoichiometry check doesn't fire (this test isolates
        // the init value domain behaviour, not stoichiometry).
        for tr in &mut m.transitions {
            tr.stoichiometry.retain(|e| e.0 != "R");
        }
        m.initial_conditions = InitialConditions::constants([
            ("S".to_string(), 99.0),
            ("I".to_string(), 1.0),
            ("R".to_string(), 0.6), // fractional on a real compartment: OK
        ]);
        validate(&m).expect("fractional init on a real compartment must validate");
    }

    /// (124e) A negative value on a REAL compartment must still be rejected —
    /// population values are nonnegative regardless of int/real.
    #[test]
    fn init_value_negative_on_real_compartment_is_rejected() {
        let mut m = load_sir();
        for c in &mut m.compartments {
            if c.name == "R" {
                c.kind = CompartmentKind::Real;
            }
        }
        m.ode_equations.push(crate::ode_equation::OdeEquation {
            compartment: "R".into(),
            derivative: Expr::const_(0.0),
        });
        for tr in &mut m.transitions {
            tr.stoichiometry.retain(|e| e.0 != "R");
        }
        m.initial_conditions = InitialConditions::constants([
            ("S".to_string(), 99.0),
            ("I".to_string(), 1.0),
            ("R".to_string(), -0.5),
        ]);
        let errs = validate(&m).expect_err("must reject negative init on real compartment");
        assert!(
            errs.iter().any(|e| matches!(e,
                ValidationError::InitialValueNegative { compartment, value }
                    if compartment == "R" && *value == -0.5)),
            "expected InitialValueNegative for 'R' = -0.5, got: {:?}", errs);
    }

    /// Regression guard for the gh#123/gh#114 reference checks: every committed
    /// golden IR (which exercises real interventions, balance, stratified init,
    /// and table lookups) must still validate. A false positive in the new
    /// checks — rejecting legitimate compiler-emitted IR — would surface here.
    #[test]
    fn all_golden_ir_validates() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../ir/golden");
        let mut checked = 0usize;
        for entry in std::fs::read_dir(dir).expect("read ir/golden dir") {
            let path = entry.expect("dir entry").path();
            let is_ir = path.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.ends_with(".ir.json"))
                .unwrap_or(false);
            if !is_ir {
                continue;
            }
            let s = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            let m = crate::from_str(&s)
                .unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
            validate(&m)
                .unwrap_or_else(|errs| panic!("{} must validate, got: {:?}", path.display(), errs));
            checked += 1;
        }
        assert!(checked > 0, "no golden .ir.json files found under {dir}");
    }

    // ── Generated quantities: state-expression legality (proposal 2026-06-25) ──
    use crate::quantity::{
        Quantity, QuantityBody, QuantitySource, TemporalReduce, ValueReduce, TimeReduce,
    };
    use crate::model::Binding;

    /// A quantity whose State expr DIRECTLY contains a forbidden leaf (`dt` — the
    /// integrator step is meaningless in a quantity read at output cadence) must
    /// be rejected at the load boundary.
    #[test]
    fn quantity_state_expr_with_dt_is_rejected() {
        let mut m = load_sir();
        m.quantities.push(Quantity {
            name: "bad".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::bin_op(
                    crate::expr::BinOp::Mul, Expr::pop("I"), Expr::dt())),
                reduce: None,
            },
        });
        let errs = validate(&m).expect_err("a quantity with `dt` must be rejected");
        assert!(errs.iter().any(|e| matches!(e,
            ValidationError::QuantityForbiddenLeaf { quantity, leaf }
                if quantity == "bad" && leaf == "dt")),
            "expected QuantityForbiddenLeaf(bad, dt), got: {:?}", errs);
    }

    /// The round-2 smuggle: a quantity's State expr is a `BindingRef` to a model
    /// binding whose BODY contains a forbidden leaf. A constructor-only check over
    /// the quantity Expr alone cannot see this; the validate context recurses
    /// transitively over `model.bindings`. (`dt` is legal in a binding used by a
    /// rate, so the binding itself validates — only the quantity reaching it is
    /// illegal.)
    #[test]
    fn quantity_binding_ref_to_forbidden_leaf_is_rejected_transitively() {
        let mut m = load_sir();
        m.bindings.push(Binding {
            name: "poison".into(),
            expr: Expr::bin_op(crate::expr::BinOp::Mul, Expr::pop("I"), Expr::dt()),
        });
        m.quantities.push(Quantity {
            name: "smuggle".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::binding_ref("poison")),
                reduce: None,
            },
        });
        let errs = validate(&m)
            .expect_err("a quantity reaching `dt` via a binding must be rejected");
        assert!(errs.iter().any(|e| matches!(e,
            ValidationError::QuantityForbiddenLeaf { quantity, leaf }
                if quantity == "smuggle" && leaf == "dt")),
            "expected transitive QuantityForbiddenLeaf(smuggle, dt), got: {:?}", errs);
    }

    /// A forbidden leaf hidden inside a reduction THRESHOLD must also be caught
    /// (the deep walk covers thresholds, not just the source expr).
    #[test]
    fn quantity_reduction_threshold_forbidden_leaf_rejected() {
        let mut m = load_sir();
        m.quantities.push(Quantity {
            name: "thr".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::pop("I")),
                reduce: Some(TemporalReduce::Time(TimeReduce::FirstAbove(
                    Expr::Projected(crate::expr::ProjectedExpr { projected: () })))),
            },
        });
        let errs = validate(&m).expect_err("a threshold with `projected` must be rejected");
        assert!(errs.iter().any(|e| matches!(e,
            ValidationError::QuantityForbiddenLeaf { quantity, leaf }
                if quantity == "thr" && leaf == "projected")),
            "expected QuantityForbiddenLeaf(thr, projected), got: {:?}", errs);
    }

    /// A clean quantity (state arithmetic + a `BindingRef` to a clean binding +
    /// a param threshold) must VALIDATE — the context must not over-reject.
    #[test]
    fn clean_quantity_validates() {
        let mut m = load_sir();
        m.bindings.push(Binding {
            name: "Ntot".into(),
            expr: Expr::pop_sum(vec!["S".into(), "I".into(), "R".into()]),
        });
        m.quantities.push(Quantity {
            name: "prev".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::bin_op(
                    crate::expr::BinOp::Div, Expr::pop("I"), Expr::binding_ref("Ntot"))),
                reduce: Some(TemporalReduce::Value(ValueReduce::Max)),
            },
        });
        m.quantities.push(Quantity {
            name: "onset".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::pop("I")),
                reduce: Some(TemporalReduce::Time(TimeReduce::FirstAbove(Expr::param("beta")))),
            },
        });
        validate(&m).expect("a clean quantity must validate");
    }

    /// A quantity referencing an unknown compartment must still be name-checked
    /// (the existing `check_expr` runs on quantity exprs too).
    #[test]
    fn quantity_unknown_compartment_is_rejected() {
        let mut m = load_sir();
        m.quantities.push(Quantity {
            name: "q".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::pop("Q")), // not declared
                reduce: None,
            },
        });
        let errs = validate(&m).expect_err("unknown compartment in a quantity must be rejected");
        assert!(errs.iter().any(|e| matches!(e,
            ValidationError::UnknownCompartment(c) if c == "Q")),
            "expected UnknownCompartment(Q), got: {:?}", errs);
    }

    // ── Simulation horizon ordering ───────────────────────────────────────────

    /// The golden model's own horizon must keep validating — this check is a
    /// tripwire on malformed IR, not a new constraint on well-formed models.
    #[test]
    fn forward_horizon_validates() {
        let m = load_sir();
        assert!(m.simulation.t_end > m.simulation.t_start, "fixture precondition");
        validate(&m).expect("a forward horizon must validate");
    }

    /// `t_end == t_start` — the degenerate case. Before this check the run
    /// exited 0 with a header-only TSV.
    #[test]
    fn degenerate_horizon_is_rejected() {
        let mut m = load_sir();
        m.simulation.t_end = m.simulation.t_start;
        let errs = validate(&m).expect_err("t_end == t_start must be rejected");
        assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidHorizon { .. })),
            "expected InvalidHorizon, got: {errs:?}");
    }

    /// `t_end < t_start` — inverted.
    #[test]
    fn inverted_horizon_is_rejected() {
        let mut m = load_sir();
        m.simulation.t_start = 10.0;
        m.simulation.t_end   = 5.0;
        let errs = validate(&m).expect_err("t_end < t_start must be rejected");
        assert!(errs.iter().any(|e| matches!(e,
            ValidationError::InvalidHorizon { t_start, t_end }
                if *t_start == 10.0 && *t_end == 5.0)),
            "expected InvalidHorizon(10, 5), got: {errs:?}");
    }

    /// Non-finite bounds are rejected on either side. A bare `t_end > t_start`
    /// ordering test would pass `t_start = -inf` and `t_end = -inf`-adjacent
    /// cases, and NaN silently compares false everywhere — so the check tests
    /// finiteness explicitly and this test pins all four corners.
    /// gh#616: an UNRESOLVED anchored horizon bakes NaN deliberately, so this
    /// check must not fire on it — `CompiledModel::new` refuses that case by
    /// name instead. But the skip is keyed on the anchor field, so a resolved
    /// model (anchor cleared) is checked again like any other.
    #[test]
    fn an_unresolved_anchor_suspends_the_horizon_check() {
        use crate::anchor::{AnchoredTime, ObsAnchor};
        let mut m = load_sir();
        m.simulation.t_end = f64::NAN;
        m.simulation.t_end_anchor = Some(AnchoredTime { anchor: ObsAnchor::Last, offset: 28.0 });
        validate(&m).expect("an unresolved anchored horizon must not trip this check");

        // Clearing the marker without fixing t_end is exactly the state the
        // resolver must never leave behind — and it is caught.
        m.simulation.t_end_anchor = None;
        let errs = validate(&m).expect_err("a cleared anchor with NaN t_end must be rejected");
        assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidHorizon { .. })),
            "expected InvalidHorizon, got: {errs:?}");
    }

    #[test]
    fn non_finite_horizon_is_rejected() {
        for (t_start, t_end) in [
            (0.0, f64::NAN),
            (f64::NAN, 100.0),
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 100.0),
        ] {
            let mut m = load_sir();
            m.simulation.t_start = t_start;
            m.simulation.t_end   = t_end;
            let errs = validate(&m).unwrap_err();
            assert!(errs.iter().any(|e| matches!(e, ValidationError::InvalidHorizon { .. })),
                "expected InvalidHorizon for ({t_start}, {t_end}), got: {errs:?}");
        }
    }

    #[test]
    fn noise_process_validation_rejects_duplicate_unknown_and_malformed_joint() {
        use std::collections::HashMap;
        use crate::transition::{DrawMethod, GammaComponent, NoiseAxis, NoiseProcess, VarianceAllocation};

        let mut m = load_sir();
        m.noise_processes.push(NoiseProcess::IndependentGamma {
            name: "env".into(),
            sigma_sq: Expr::const_(0.1),
            sigma_sq_grad: HashMap::new(),
        });
        m.noise_processes.push(NoiseProcess::IndependentGamma {
            name: "env".into(),
            sigma_sq: Expr::const_(0.2),
            sigma_sq_grad: HashMap::new(),
        });
        let errs = validate(&m).expect_err("duplicate noise driver must fail");
        assert!(errs.iter().any(|e| matches!(e, ValidationError::DuplicateNoiseDriver(n) if n == "env")),
            "expected DuplicateNoiseDriver, got: {errs:?}");

        let mut m2 = load_sir();
        m2.transitions[0].draw_method = DrawMethod::SharedOverdispersed { driver: "missing".into() };
        let errs2 = validate(&m2).expect_err("unknown noise driver must fail");
        assert!(errs2.iter().any(|e| matches!(e,
            ValidationError::UnknownNoiseDriver { transition, driver }
                if *transition == m2.transitions[0].name && driver == "missing")),
            "expected UnknownNoiseDriver, got: {errs2:?}");

        // Malformed JointGamma: non-increasing consumers + time-dependent fraction + output mismatch.
        let mut m3 = load_sir();
        m3.noise_processes.push(NoiseProcess::JointGamma {
            name: "env".into(),
            output_axes: vec![NoiseAxis {
                label: "a".into(),
                dim: "age".into(),
                levels: vec!["c".into(), "a".into()],
            }],
            outputs: vec!["env_c".into(), "env_a".into()],
            component_axis: None,
            source_table: None,
            sigma_sq: Expr::time(),
            allocation: VarianceAllocation::Components {
                components: vec![GammaComponent {
                    name: "s0".into(),
                    fraction: Expr::const_(0.5),
                    consumers: vec![1, 0],
                }],
            },
        });
        let errs3 = validate(&m3).expect_err("malformed JointGamma must fail");
        assert!(errs3.iter().any(|e| matches!(e,
            ValidationError::MalformedNoiseProcess { process, reason }
                if process == "env" && reason.contains("simulation time"))),
            "expected time dependency error, got: {errs3:?}");
        assert!(errs3.iter().any(|e| matches!(e,
            ValidationError::MalformedNoiseProcess { process, reason }
                if process == "env" && reason.contains("strictly increasing"))),
            "expected strictly increasing consumer error, got: {errs3:?}");
    }
}
