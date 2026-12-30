//! The declared model: a camdl model as its author wrote it, before expansion.
//!
//! These are the types of the `declared` section of the IR envelope. The
//! compiler writes the section from the same compile that writes the model; a
//! model diff reads two of them and decides, declaration by declaration, what
//! differs.
//!
//! The types mirror the compiler's parsed tree (`ocaml/lib/compiler/ast.ml`)
//! with two things removed and three added:
//!
//! - removed: source locations and `#'` doc comments. Neither is part of what
//!   a model says, so two models that differ only in them have equal values
//!   here. There is no parenthesis node either, because the parsed tree has
//!   none.
//! - added: on every name in an expression, what it resolved to
//!   ([`NameKind`]); on every top-level expression, its KaTeX rendering and
//!   the names it reads ([`DeclaredExpr`]); and, on a few declarations, facts
//!   the compiler resolves that the declaration alone does not state
//!   ([`DimensionDecl::levels`], [`CompartmentDecl::dims`], and `expands_to`).
//!
//! Sameness of two expressions is `==` on [`ExprTree`]. Nothing is normalized:
//! `beta * S * I` and `S * beta * I` are different trees.
//!
//! This crate depends on nothing in the workspace. A document of these types
//! is versioned by [`DeclaredModel::schema_version`] alone and is readable
//! without the reader for compiled models.
//!
//! # Reading a document
//!
//! A document's `schema_version` is checked where it is read, by this crate,
//! so a reader with no `ir` crate gets the same refusal:
//!
//! - [`DeclaredModel::from_json_str`] reads a standalone document and refuses
//!   a version this crate does not understand, naming the version found and
//!   the versions understood.
//! - [`DeclaredSection`] is what an IR envelope holds. It has three states,
//!   not two: not recorded, recorded, and recorded at a version this build
//!   does not understand. The third keeps the document's text, so a command
//!   that reads a compiled model and writes it back carries the section
//!   through unchanged, and a diff can say "unsupported version N" instead of
//!   "not recorded".
//! - A [`DeclaredModel`] cannot hold an unknown version at all:
//!   [`SchemaVersion`] refuses one when it is deserialized.
//!
//! # Compiled models are copied as bytes
//!
//! This section travels inside a compiled model's envelope, and tooling that
//! handles the two together (a bundle, a diff, `publish`) must copy a compiled
//! model as bytes with a digest and never re-serialize it. In particular a
//! compiled model must never pass through a generic `serde_json::Value`: in
//! this workspace `Value` sorts object keys, the order of a model's
//! `initial_conditions` is part of its identity, and the round trip therefore
//! yields a different model (`rust/crates/ir/tests/value_round_trip.rs` pins
//! this). To take the section out of an envelope, parse the envelope with a
//! typed reader, or extract the `declared` member's own text.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;

/// The schema version still emitted for models without v2-only declared
/// constructs (`order_by`, `level(D)` tables, `advance(D)`, generalized `cmp`
/// guards).
pub const SCHEMA_VERSION_V1: u32 = 1;

/// The latest schema version this crate writes.
pub const SCHEMA_VERSION: u32 = 2;

/// Every schema version this crate reads. Published documents are read for as
/// long as they are cited, so a version is added here and never removed.
pub const SUPPORTED_SCHEMA_VERSIONS: &[u32] = &[SCHEMA_VERSION_V1, SCHEMA_VERSION];

// ── Versions and reading ────────────────────────────────────────────────────

/// Why a declared-model document could not be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeclaredError {
    /// The document's `schema_version` is not one this build reads.
    UnsupportedVersion { found: u32, supported: &'static [u32] },
    /// The envelope it was asked of holds no declared section.
    NotRecorded,
    /// The text is not a declared-model document of its stated version.
    Malformed(String),
}

impl std::fmt::Display for DeclaredError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedVersion { found, supported } => {
                let known: Vec<String> = supported.iter().map(u32::to_string).collect();
                write!(
                    f,
                    "declared model has schema_version {found}; this build reads {}",
                    known.join(", ")
                )
            }
            Self::NotRecorded => f.write_str("no declared model is recorded"),
            Self::Malformed(why) => write!(f, "declared model is malformed: {why}"),
        }
    }
}

impl std::error::Error for DeclaredError {}

/// The schema version of a declared-model document, known to be one this
/// crate reads. The only way to make one is
/// [`SchemaVersion::new`], which refuses any other, so a [`DeclaredModel`]
/// holding an unknown version cannot exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SchemaVersion(u32);

impl SchemaVersion {
    /// The latest version this crate writes.
    pub const CURRENT: SchemaVersion = SchemaVersion(SCHEMA_VERSION);
    /// Schema version 1 (models without v2-only declared constructs).
    pub const V1: SchemaVersion = SchemaVersion(SCHEMA_VERSION_V1);

    pub fn new(version: u32) -> Result<Self, DeclaredError> {
        if SUPPORTED_SCHEMA_VERSIONS.contains(&version) {
            Ok(Self(version))
        } else {
            Err(DeclaredError::UnsupportedVersion {
                found: version,
                supported: SUPPORTED_SCHEMA_VERSIONS,
            })
        }
    }

    pub fn get(self) -> u32 {
        self.0
    }
}

impl Serialize for SchemaVersion {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u32(self.0)
    }
}

impl<'de> Deserialize<'de> for SchemaVersion {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let version = u32::deserialize(d)?;
        Self::new(version).map_err(serde::de::Error::custom)
    }
}

/// The version field of a document, read before anything else is trusted.
#[derive(Deserialize)]
struct VersionOnly {
    schema_version: u32,
}

fn peek_version(text: &str) -> Result<u32, DeclaredError> {
    serde_json::from_str::<VersionOnly>(text)
        .map(|v| v.schema_version)
        .map_err(|e| DeclaredError::Malformed(format!("no readable schema_version: {e}")))
}

/// The declared section of an IR envelope: absent, readable, or recorded at a
/// version this build does not read.
///
/// Three states, because "absent" and "present but not readable by this
/// build" lead to different statements downstream: a diff of a model with no
/// section says "not recorded"; of a model whose section is newer than the
/// reader, "unsupported version N". Neither stops the model from loading or
/// running: the section is not part of the model.
#[derive(Debug, Clone)]
pub enum DeclaredSection {
    /// The envelope has no section: it was written without the compiler.
    NotRecorded,
    /// A section of a version this build reads.
    Recorded(Box<DeclaredModel>),
    /// A section whose `schema_version` this build does not read. `raw` is the
    /// document exactly as it was read, and is what is written back.
    UnsupportedVersion { schema_version: u32, raw: Box<RawValue> },
}

impl DeclaredSection {
    /// The value an envelope field takes when the JSON has no `declared`
    /// member. Named, and not a `Default` impl, so that code constructing an
    /// envelope has to say which state it means.
    pub fn not_recorded() -> Self {
        Self::NotRecorded
    }

    pub fn is_not_recorded(&self) -> bool {
        matches!(self, Self::NotRecorded)
    }

    /// The declared model, or why there is none to read.
    pub fn recorded(&self) -> Result<&DeclaredModel, DeclaredError> {
        match self {
            Self::Recorded(model) => Ok(model),
            Self::NotRecorded => Err(DeclaredError::NotRecorded),
            Self::UnsupportedVersion { schema_version, .. } => Err(DeclaredError::UnsupportedVersion {
                found: *schema_version,
                supported: SUPPORTED_SCHEMA_VERSIONS,
            }),
        }
    }

    fn from_raw(raw: Box<RawValue>) -> Result<Self, DeclaredError> {
        let schema_version = peek_version(raw.get())?;
        if SUPPORTED_SCHEMA_VERSIONS.contains(&schema_version) {
            let model: DeclaredModel = serde_json::from_str(raw.get())
                .map_err(|e| DeclaredError::Malformed(e.to_string()))?;
            Ok(Self::Recorded(Box::new(model)))
        } else {
            Ok(Self::UnsupportedVersion { schema_version, raw })
        }
    }
}

/// Two sections are equal when they are in the same state and say the same
/// thing; two unsupported sections, when their text is the same.
impl PartialEq for DeclaredSection {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::NotRecorded, Self::NotRecorded) => true,
            (Self::Recorded(a), Self::Recorded(b)) => a == b,
            (
                Self::UnsupportedVersion { schema_version: va, raw: ra },
                Self::UnsupportedVersion { schema_version: vb, raw: rb },
            ) => va == vb && ra.get() == rb.get(),
            _ => false,
        }
    }
}

impl Serialize for DeclaredSection {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::NotRecorded => s.serialize_none(),
            Self::Recorded(model) => model.serialize(s),
            Self::UnsupportedVersion { raw, .. } => raw.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for DeclaredSection {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match Option::<Box<RawValue>>::deserialize(d)? {
            None => Ok(Self::NotRecorded),
            Some(raw) => Self::from_raw(raw).map_err(serde::de::Error::custom),
        }
    }
}

// ── The document ────────────────────────────────────────────────────────────

/// One model as its author declared it. Every list is in declaration order;
/// a block that appears more than once in the source contributes its entries
/// in order.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DeclaredModel {
    pub schema_version: SchemaVersion,
    pub compile_inputs: CompileInputs,
    /// `time_unit = 'days`.
    pub time_unit: Option<UnitLit>,
    /// `description = "..."`.
    pub description: Option<String>,
    /// `origin = "2024-01-01"`, as written.
    pub origin: Option<String>,
    pub dimensions: Vec<DimensionDecl>,
    pub compartments: Vec<CompartmentDecl>,
    pub stratify: Vec<StratifyDecl>,
    pub parameters: Vec<ParameterDecl>,
    pub definitions: Vec<DefinitionDecl>,
    pub tables: Vec<TableDecl>,
    pub time_inputs: Vec<TimeInputDecl>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub noise: Vec<NoiseDecl>,
    pub timepoints: Vec<TimepointDecl>,
    pub transitions: Vec<TransitionDecl>,
    pub ode_equations: Vec<OdeDecl>,
    pub balance: Vec<BalanceDecl>,
    pub initial: Vec<InitialDecl>,
    pub observations: Vec<ObservationDecl>,
    pub interventions: Vec<InterventionDecl>,
    pub events: Vec<InterventionDecl>,
    pub reactive_interventions: Vec<ReactiveDecl>,
    pub scenarios: Vec<ScenarioDecl>,
    pub simulation: Option<SimulationDecl>,
    pub output: Option<OutputDecl>,
    pub quantities: Vec<QuantityDecl>,
    pub contrasts: Vec<ContrastDecl>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeclaredModelWire {
    schema_version: SchemaVersion,
    compile_inputs: CompileInputs,
    time_unit: Option<UnitLit>,
    description: Option<String>,
    origin: Option<String>,
    dimensions: Vec<DimensionDecl>,
    compartments: Vec<CompartmentDecl>,
    stratify: Vec<StratifyDecl>,
    parameters: Vec<ParameterDecl>,
    definitions: Vec<DefinitionDecl>,
    tables: Vec<TableDecl>,
    time_inputs: Vec<TimeInputDecl>,
    #[serde(default)]
    noise: Vec<NoiseDecl>,
    timepoints: Vec<TimepointDecl>,
    transitions: Vec<TransitionDecl>,
    ode_equations: Vec<OdeDecl>,
    balance: Vec<BalanceDecl>,
    initial: Vec<InitialDecl>,
    observations: Vec<ObservationDecl>,
    interventions: Vec<InterventionDecl>,
    events: Vec<InterventionDecl>,
    reactive_interventions: Vec<ReactiveDecl>,
    scenarios: Vec<ScenarioDecl>,
    simulation: Option<SimulationDecl>,
    output: Option<OutputDecl>,
    quantities: Vec<QuantityDecl>,
    contrasts: Vec<ContrastDecl>,
}

impl<'de> Deserialize<'de> for DeclaredModel {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let w = DeclaredModelWire::deserialize(d)?;
        let model = Self {
            schema_version: w.schema_version,
            compile_inputs: w.compile_inputs,
            time_unit: w.time_unit,
            description: w.description,
            origin: w.origin,
            dimensions: w.dimensions,
            compartments: w.compartments,
            stratify: w.stratify,
            parameters: w.parameters,
            definitions: w.definitions,
            tables: w.tables,
            time_inputs: w.time_inputs,
            noise: w.noise,
            timepoints: w.timepoints,
            transitions: w.transitions,
            ode_equations: w.ode_equations,
            balance: w.balance,
            initial: w.initial,
            observations: w.observations,
            interventions: w.interventions,
            events: w.events,
            reactive_interventions: w.reactive_interventions,
            scenarios: w.scenarios,
            simulation: w.simulation,
            output: w.output,
            quantities: w.quantities,
            contrasts: w.contrasts,
        };
        let req = model.required_schema_version();
        if model.schema_version.get() < req {
            return Err(serde::de::Error::custom(format!(
                "declared model has schema_version {} but contains v{req}-only constructs",
                model.schema_version.get()
            )));
        }
        Ok(model)
    }
}

impl DeclaredModel {
    /// Minimum declared schema version required to represent this model
    /// losslessly: `2` when any v2-only construct (`order_by` on a file-read
    /// dimension, `TableKind::Level`, `Action::Advance`, or `Guard::Cmp`) is
    /// present, and `1` otherwise.
    pub fn required_schema_version(&self) -> u32 {
        fn guard_needs_v2(g: &Guard) -> bool {
            match g {
                Guard::Eq { .. } | Guard::Neq { .. } | Guard::Table { .. } => false,
                Guard::Cmp { .. } => true,
                Guard::And { lhs, rhs } | Guard::Or { lhs, rhs } => {
                    guard_needs_v2(lhs) || guard_needs_v2(rhs)
                }
            }
        }
        fn expr_needs_v2(e: &ExprTree) -> bool {
            match e {
                ExprTree::Const { .. }
                | ExprTree::Unit { .. }
                | ExprTree::Ident { .. }
                | ExprTree::ObsAccess { .. }
                | ExprTree::RunMember { .. }
                | ExprTree::Str { .. } => false,
                ExprTree::Index { indices, .. } => indices.iter().any(item_needs_v2),
                ExprTree::BinOp { lhs, rhs, .. } | ExprTree::Range { lo: lhs, hi: rhs } => {
                    expr_needs_v2(lhs) || expr_needs_v2(rhs)
                }
                ExprTree::UnOp { arg, .. } => expr_needs_v2(arg),
                ExprTree::Sum { guard, body, .. } => {
                    guard.as_ref().is_some_and(guard_needs_v2) || expr_needs_v2(body)
                }
                ExprTree::Cond { pred, then_, else_ } => {
                    expr_needs_v2(pred) || expr_needs_v2(then_) || expr_needs_v2(else_)
                }
                ExprTree::Call { args, .. } => args.iter().any(|a| expr_needs_v2(&a.value)),
                ExprTree::List { items } => items.iter().any(expr_needs_v2),
            }
        }
        fn item_needs_v2(it: &IndexItem) -> bool {
            match it {
                IndexItem::Positional { value } | IndexItem::Named { value, .. } => {
                    expr_needs_v2(value)
                }
            }
        }
        fn dexpr_needs_v2(d: &DeclaredExpr) -> bool {
            expr_needs_v2(&d.tree)
        }
        fn opt_dexpr_needs_v2(d: &Option<DeclaredExpr>) -> bool {
            d.as_ref().is_some_and(dexpr_needs_v2)
        }
        fn args_needs_v2(args: &[Arg]) -> bool {
            args.iter().any(|a| expr_needs_v2(&a.value))
        }
        fn stoich_needs_v2(s: &StoichRef) -> bool {
            s.indices.iter().any(item_needs_v2)
        }
        fn sched_core_needs_v2(sc: &ScheduleCore) -> bool {
            match sc {
                ScheduleCore::Every { every } => dexpr_needs_v2(every),
                ScheduleCore::At { times } => times.iter().any(dexpr_needs_v2),
            }
        }
        fn action_needs_v2(a: &Action) -> bool {
            match a {
                Action::Advance { .. } => true,
                Action::Transfer { args } => args_needs_v2(args),
                Action::Set { indices, value, .. } => {
                    indices.iter().any(item_needs_v2) || dexpr_needs_v2(value)
                }
                Action::Add { indices, count, .. } => {
                    indices.iter().any(item_needs_v2) || dexpr_needs_v2(count)
                }
            }
        }
        fn schedule_needs_v2(s: &Schedule) -> bool {
            match s {
                Schedule::AtTimes { times } => times.iter().any(dexpr_needs_v2),
                Schedule::AtList { list } => dexpr_needs_v2(list),
                Schedule::Recurring { every, from, to } => {
                    dexpr_needs_v2(every)
                        || from.as_deref().is_some_and(dexpr_needs_v2)
                        || to.as_deref().is_some_and(dexpr_needs_v2)
                }
                Schedule::EveryAtDay { period, at_day } => {
                    dexpr_needs_v2(period) || dexpr_needs_v2(at_day)
                }
            }
        }
        fn trig_needs_v2(t: &TriggerPred) -> bool {
            match t {
                TriggerPred::Atom { value } => dexpr_needs_v2(value),
                TriggerPred::And { lhs, rhs } | TriggerPred::Or { lhs, rhs } => {
                    trig_needs_v2(lhs) || trig_needs_v2(rhs)
                }
                TriggerPred::Not { arg } => trig_needs_v2(arg),
            }
        }

        let has_v2 = self.dimensions.iter().any(|d| {
            matches!(d.source, DimSource::Read { order_by: Some(_), .. })
        }) || self.compartments.iter().any(|c| opt_dexpr_needs_v2(&c.expr))
            || self.parameters.iter().any(|p| {
                p.bounds
                    .as_ref()
                    .is_some_and(|b| dexpr_needs_v2(&b.lo) || dexpr_needs_v2(&b.hi))
                    || p.prior.as_ref().is_some_and(|pr| args_needs_v2(&pr.args))
            })
            || self.definitions.iter().any(|d| dexpr_needs_v2(&d.body))
            || self.tables.iter().any(|t| {
                matches!(t.kind, TableKind::Level { .. }) || dexpr_needs_v2(&t.value)
            })
            || self.time_inputs.iter().any(|ti| {
                ti.args.iter().any(|a| match &a.value {
                    TimeInputValue::Str { .. } => false,
                    TimeInputValue::Expr { value } => dexpr_needs_v2(value),
                })
            })
            || self.noise.iter().any(|n| dexpr_needs_v2(&n.intensity))
            || self.timepoints.iter().any(|tp| dexpr_needs_v2(&tp.time))
            || self.transitions.iter().any(|t| {
                t.guard.as_ref().is_some_and(guard_needs_v2)
                    || t.from.iter().any(stoich_needs_v2)
                    || match &t.to {
                        Destination::Sum { compartments } => {
                            compartments.iter().any(stoich_needs_v2)
                        }
                        Destination::Branch { arms } => {
                            arms.iter().any(|a| stoich_needs_v2(&a.to) || dexpr_needs_v2(&a.weight))
                        }
                    }
                    || match &t.dynamics {
                        Dynamics::Rate { rate } => dexpr_needs_v2(rate),
                        Dynamics::Via { args, .. } => args_needs_v2(args),
                    }
            })
            || self.ode_equations.iter().any(|o| dexpr_needs_v2(&o.derivative))
            || self.balance.iter().any(|b| dexpr_needs_v2(&b.expr))
            || self.initial.iter().any(|i| {
                i.indices.iter().any(item_needs_v2)
                    || match &i.value {
                        InitialValue::Expr { value } => dexpr_needs_v2(value),
                        InitialValue::Law { law } => args_needs_v2(&law.args),
                    }
            })
            || self.observations.iter().any(|o| {
                o.flow_lets.iter().any(|fl| dexpr_needs_v2(&fl.body))
                    || args_needs_v2(&o.measurement.likelihood.args)
                    || o.projection.as_ref().is_some_and(|p| match p {
                        Projection::Incidence { indices, .. } => indices.iter().any(item_needs_v2),
                        Projection::Derived { value } => dexpr_needs_v2(value),
                    })
                    || o.emit_schedule.as_ref().is_some_and(sched_core_needs_v2)
                    || o.covers.as_ref().is_some_and(|c| opt_dexpr_needs_v2(&c.span))
            })
            || self
                .interventions
                .iter()
                .chain(self.events.iter())
                .any(|iv| {
                    iv.guard.as_ref().is_some_and(guard_needs_v2)
                        || iv.actions.iter().any(action_needs_v2)
                        || schedule_needs_v2(&iv.schedule)
                })
            || self.reactive_interventions.iter().any(|r| {
                r.guard.as_ref().is_some_and(guard_needs_v2)
                    || trig_needs_v2(&r.when)
                    || opt_dexpr_needs_v2(&r.after)
                    || opt_dexpr_needs_v2(&r.once)
                    || opt_dexpr_needs_v2(&r.cooldown)
                    || action_needs_v2(&r.action)
            })
            || self.scenarios.iter().any(|s| {
                s.fields.iter().any(|f| match f {
                    ScenarioField::Set { values } | ScenarioField::Scale { values } => {
                        values.iter().any(|a| dexpr_needs_v2(&a.value))
                    }
                    ScenarioField::TEnd { value } => dexpr_needs_v2(value),
                    ScenarioField::Label { .. }
                    | ScenarioField::Enable { .. }
                    | ScenarioField::Disable { .. }
                    | ScenarioField::Compose { .. }
                    | ScenarioField::Extends { .. } => false,
                })
            })
            || self.simulation.as_ref().is_some_and(|s| {
                dexpr_needs_v2(&s.from)
                    || dexpr_needs_v2(&s.to)
                    || opt_dexpr_needs_v2(&s.dt)
                    || opt_dexpr_needs_v2(&s.atol)
                    || opt_dexpr_needs_v2(&s.rtol)
            })
            || self.output.as_ref().is_some_and(|o| {
                o.trajectories.as_ref().is_some_and(|t| sched_core_needs_v2(&t.schedule))
            })
            || self.quantities.iter().any(|q| dexpr_needs_v2(&q.body))
            || self.contrasts.iter().any(|c| dexpr_needs_v2(&c.body));

        if has_v2 { SCHEMA_VERSION } else { SCHEMA_VERSION_V1 }
    }

    /// Read a standalone declared-model document. The version is checked
    /// first, so a document from a newer camdl is refused with
    /// [`DeclaredError::UnsupportedVersion`] and not with a complaint about
    /// whichever of its fields this build happens not to know.
    pub fn from_json_str(text: &str) -> Result<Self, DeclaredError> {
        SchemaVersion::new(peek_version(text)?)?;
        serde_json::from_str(text).map_err(|e| DeclaredError::Malformed(e.to_string()))
    }
}

/// What entered the compile from outside the model file. Two compiles of one
/// file that differ here can produce different models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompileInputs {
    /// Compile-time `--set name=value` overrides, in the order given.
    pub set_values: Vec<SetValue>,
    /// Every file the compiler read (dimension levels, tables, time inputs),
    /// by the path the model names and the digest of its bytes.
    pub files: Vec<FileInput>,
}

/// One compile-time `--set name=value` override.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetValue {
    pub name: String,
    pub value: f64,
}

/// One file the compiler read while compiling the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileInput {
    /// As written in the model, relative to the model file.
    pub path: String,
    /// Hex SHA-256 of the file's bytes. `None` only when the file could not be
    /// re-opened to hash it.
    pub sha256: Option<String>,
}

// ── Expressions ─────────────────────────────────────────────────────────────

/// A declaration's text exactly as its author wrote it, from the first token of
/// the declaration to its last (a `#'` doc block above it is not part of it).
///
/// For display only. Two declarations are compared on their parsed trees, never
/// on this text: the parser reads different spellings as one tree (`×` and `*`),
/// so equal models can have different text. `None` means the compiler had no
/// source text for the declaration, and a reader shows that as "not recorded".
pub type SourceText = Option<String>;

/// A top-level expression of a declaration: the parsed tree sameness is
/// decided on, the rendering that is shown, and the names it reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeclaredExpr {
    pub tree: ExprTree,
    pub katex: String,
    /// Why `katex` does not show the whole tree; empty when it does. Each
    /// reason appears once, in the order of [`KatexLoss`]. A reader shows the
    /// declaration's text as written beside a rendering that has any.
    pub katex_loss: Vec<KatexLoss>,
    /// Every name the tree reads, once each, in order of first appearance.
    pub reads: Vec<NameRef>,
}

/// One way the KaTeX rendering of an expression fails to show what its tree
/// holds: something the tree has and the rendering leaves out, or a grouping
/// the rendering does not keep. The compiler computes it beside the renderer
/// (`Latex.tex_loss`); it errs towards reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KatexLoss {
    /// `0.5 'per_day` is rendered `0.5`.
    UnitDropped,
    /// The rendered digits do not read back as the number.
    NumberRounded,
    /// A list, a range, `observations.x` or a run member is rendered as a dot.
    Placeholder,
    /// A product or quotient is regrouped into one fraction, or an operand is
    /// rendered without the parentheses its position needs.
    GroupingChanged,
    /// A `sum` is rendered without its dimension and its `where` guard.
    SumRangeDropped,
    /// `f(rate = x)` is rendered `f(x)`.
    ArgumentNamesDropped,
    /// `S[age = a]` is rendered as `S[a]` is.
    IndexDimensionDropped,
    /// A quoted string is rendered as a name is.
    StringAsName,
    /// A name is rendered as its `@symbol`.
    SymbolOverride,
}

/// An expression as the parser read it (`expr` in `ast.ml`), without source
/// locations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ExprTree {
    /// A bare number. `1` and `1.0` are the same constant.
    Const { value: f64 },
    /// A number with a unit literal: `7 'days`.
    Unit { value: f64, unit: UnitLit },
    /// A bare name.
    Ident { name: NameRef },
    /// An indexed name: `S[child]`, `S[age = child]`.
    Index { name: NameRef, indices: Vec<IndexItem> },
    BinOp { op: BinOp, lhs: Box<ExprTree>, rhs: Box<ExprTree> },
    UnOp { op: UnOp, arg: Box<ExprTree> },
    /// `sum(var in dim [where guard], body)`. The flat form with several
    /// binders is nested `Sum` nodes, as the parser produces it.
    Sum { var: String, dim: String, guard: Option<Guard>, body: Box<ExprTree> },
    /// `if pred then then_ else else_`.
    Cond {
        pred: Box<ExprTree>,
        #[serde(rename = "then")]
        then_: Box<ExprTree>,
        #[serde(rename = "else")]
        else_: Box<ExprTree>,
    },
    /// `fname(kw = v, ...)`.
    Call { function: String, args: Vec<Arg> },
    /// `[1.0, 2.0]`, possibly nested.
    List { items: Vec<ExprTree> },
    /// `7:100`, only inside a list.
    Range { lo: Box<ExprTree>, hi: Box<ExprTree> },
    /// `observations.<stream>`, only inside a quantity body.
    ObsAccess { stream: String },
    /// `<run>.<quantities|observations>.<member>`, only inside a contrast body.
    RunMember { run: String, namespace: RunNamespace, member: String },
    /// A quoted string: a file path, a date, a reason. Not a name, and not in
    /// `reads`.
    Str { value: String },
}

/// One keyword argument of a call, a distribution or a staging law.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arg {
    pub name: String,
    pub value: ExprTree,
}

/// A name in an expression, tagged with what the compiler resolved it to. The
/// tag is what lets a rename map rewrite compartment names without touching a
/// parameter of the same spelling.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NameRef {
    pub name: String,
    pub kind: NameKind,
}

/// What a name in an expression refers to, as the compiler resolved it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NameKind {
    Compartment,
    Parameter,
    /// A `let`, whether the compiler later inlines it, keeps it as a binding
    /// or folds it to a constant.
    Definition,
    Table,
    /// A `forcing` declaration.
    TimeInput,
    /// A `noise` declaration (shared environmental stochasticity driver).
    Noise,
    /// A variable bound by an index binding or a `sum`.
    IndexVar,
    /// A level of a dimension, written as a literal index: `S[child]`.
    Level,
    /// A name the language defines: `t`, `dt`, `projected`, `pi`, `e`,
    /// `origin`, `t_start`, `t_end`.
    Builtin,
    /// A column of an observation stream's data file, read by its likelihood
    /// or its `covers` span.
    DataColumn,
    /// A quantity, named inside a quantity or contrast body.
    Quantity,
    /// An observation stream, named by a reporting form or a trigger.
    Stream,
    /// A transition, named by a reporting form.
    Transition,
    /// A dimension, named as a forcing argument.
    Dimension,
    /// `first_obs` or `last_obs`: a time read from the data, not the model.
    ObsAnchor,
    /// A word the enclosing form reads as text and not as a name: the `dim`
    /// of `unchecked_dim(...)`, a forcing argument that selects from a closed
    /// set (`method = linear`).
    Keyword,
    /// No rule classifies the name at this position. The compiler's test
    /// suite fails on any in a golden; one in a user's model marks a
    /// construct the classification does not yet cover.
    Unresolved,
}

/// A unit literal: `'days`, `'per_day`, `'count`, ...
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitLit {
    Days,
    Weeks,
    Months,
    Years,
    PerDay,
    PerWeek,
    PerMonth,
    PerYear,
    Count,
    Ratio,
}

/// A binary operator: arithmetic or a comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Eq,
    Neq,
    Lt,
    Gt,
    Le,
    Ge,
}

/// A unary operator or one-argument built-in function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnOp {
    Neg,
    Exp,
    Log,
    Sqrt,
    Abs,
    Floor,
    Ceil,
    Sin,
    Cos,
    Tanh,
    /// `sum(e)` with no binder: the value of `e`, stated as a total.
    Total,
}

/// Which members of a run a contrast body reads: its quantities or its
/// observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunNamespace {
    Quantities,
    Observations,
}

/// One index of an indexed name, positional or named: `S[child]` or
/// `S[age = child]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum IndexItem {
    Positional { value: ExprTree },
    Named { dim: String, value: ExprTree },
}

/// A loop binder on a declaration, which repeats it over a dimension's levels:
/// `[a in age]`,
/// `[(a, a_next) in consecutive(age)]`, `[c in compartments]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum IndexBinding {
    In { var: String, dim: String },
    Consecutive { var: String, var_next: String, dim: String },
    Compartments { var: String },
}

/// A `where` predicate restricting which index combinations a declaration or
/// a `sum` covers: index comparisons, constant table-cell comparisons, and
/// generalized structured static comparisons (`Cmp`, schema v2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Guard {
    Eq { lhs: String, rhs: String },
    Neq { lhs: String, rhs: String },
    Table { table: String, indices: Vec<String>, op: RelOp, operand: GuardOperand },
    /// Generalized static comparison (schema v2) preserving nested `level(D)`
    /// lookups, named axes, and `NameRef` dependency edges.
    Cmp { lhs: Box<ExprTree>, op: RelOp, rhs: Box<ExprTree> },
    And { lhs: Box<Guard>, rhs: Box<Guard> },
    Or { lhs: Box<Guard>, rhs: Box<Guard> },
}

/// A comparison in a table-cell guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

/// The right-hand side of a table-cell guard: a number or a name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum GuardOperand {
    Num { value: f64 },
    Name { name: String },
}

// ── Dimensions, compartments, stratification ────────────────────────────────

/// A dimension declaration: a named set of levels that compartments,
/// parameters and tables can be stratified or indexed by.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DimensionDecl {
    pub name: String,
    pub source: DimSource,
    /// The levels the compile used. For an inline source these are the levels
    /// written; for a file source, the levels read.
    pub levels: Vec<String>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// Where a dimension's levels come from: written inline, or read from a file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum DimSource {
    Inline,
    /// `read("path", column = "col"[, order_by = "key"])`. `order_by` is
    /// omitted on the wire when absent and requires schema v2 when present.
    Read {
        path: String,
        column: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        order_by: Option<String>,
    },
}

/// A compartment declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompartmentDecl {
    pub name: String,
    pub kind: CompartmentKind,
    /// The dimensions this compartment is stratified by, resolved from the
    /// `stratify` declarations.
    pub dims: Vec<String>,
    /// The expanded compartment names this declaration produced. `None`:
    /// not recorded. Empty (`Some([])`) for a derived compartment.
    pub expands_to: Option<Vec<String>>,
    /// Defining algebraic expression for a `derived` compartment; omitted for
    /// simulated (`integer` and `real`) compartments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expr: Option<DeclaredExpr>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// Whether a compartment holds an integer count, a real value, or is defined
/// algebraically as a derived compartment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompartmentKind {
    Integer,
    Real,
    Derived,
}

/// A stratification declaration, `stratify by dim [only A, B]`: the
/// compartments it names, or all of them, are split by the dimension's levels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratifyDecl {
    pub dim: String,
    pub only: Option<Vec<String>>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

// ── Parameters, definitions, tables, time inputs ────────────────────────────

/// A parameter declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParameterDecl {
    pub name: String,
    /// Empty for a scalar parameter.
    pub dims: Vec<String>,
    pub kind: ParamKind,
    /// An explicit `dim` clause.
    pub dim: Option<DimAnnotation>,
    pub bounds: Option<Bounds>,
    pub prior: Option<PriorDecl>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// The kind of value a parameter, `let`, table cell or observation column is
/// declared to hold (the `param_kind` production in `parser.mly`).
///
/// An unknown kind is refused when the IR is deserialized. Each kind's
/// dimension is `Dimcheck.kind_dim` in the OCaml IR library: a rate is per
/// unit time, a probability dimensionless, a count a population, an instant
/// and a duration a time (`[T]`); a positive or real value carries no
/// dimension of its own. Serializes to the snake_case strings `"rate"`,
/// `"probability"`, and so on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamKind {
    Rate,
    Probability,
    Count,
    Positive,
    Real,
    Instant,
    Duration,
}

impl ParamKind {
    /// The snake_case string used in IR JSON (mirrors the `serde` rename).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Rate        => "rate",
            Self::Probability => "probability",
            Self::Count       => "count",
            Self::Positive    => "positive",
            Self::Real        => "real",
            Self::Instant     => "instant",
            Self::Duration    => "duration",
        }
    }
}

impl std::fmt::Display for ParamKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// An explicit dimension, given by a `dim` clause: exponents of population and
/// of time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DimAnnotation {
    pub population: i32,
    pub time: i32,
}

/// The declared range of a parameter, `in [lo, hi]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bounds {
    pub lo: DeclaredExpr,
    pub hi: DeclaredExpr,
}

/// A parameter's prior, `~ family(kw = v, ...) [| dim]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriorDecl {
    pub family: String,
    pub args: Vec<Arg>,
    /// The `| dim` clause of a partially pooled prior.
    pub pool_over: Option<String>,
}

/// A definition (`let`): a named expression, optionally indexed or shaped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DefinitionDecl {
    pub name: String,
    pub indices: Vec<IndexBinding>,
    /// The dimensions of a shaped literal; `None` for a scalar or indexed let.
    pub shape: Option<Vec<String>>,
    /// An optional kind annotation.
    pub kind: Option<ParamKind>,
    pub dim: Option<DimAnnotation>,
    pub body: DeclaredExpr,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// Whether one cell of a table holds a single value or a variable-length list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellCount {
    One,
    Many,
}

/// Cell value kind of a table declaration: a numeric/temporal [`ParamKind`]
/// (serialized as the v1 snake_case string) or a compile-time symbolic
/// `level(DIM)` map (schema v2, serialized as `{"level": {"dim": "DIM"}}`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TableKind {
    Value(ParamKind),
    Level { dim: String },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LevelKindPayload {
    dim: String,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum TableKindTagged {
    Level(LevelKindPayload),
}

impl Serialize for TableKind {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Value(pk) => pk.serialize(s),
            Self::Level { dim } => {
                TableKindTagged::Level(LevelKindPayload { dim: dim.clone() }).serialize(s)
            }
        }
    }
}

impl<'de> Deserialize<'de> for TableKind {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        match v {
            serde_json::Value::String(_) => {
                serde_json::from_value::<ParamKind>(v)
                    .map(Self::Value)
                    .map_err(serde::de::Error::custom)
            }
            serde_json::Value::Object(_) => {
                let TableKindTagged::Level(LevelKindPayload { dim }) =
                    serde_json::from_value::<TableKindTagged>(v)
                        .map_err(serde::de::Error::custom)?;
                Ok(Self::Level { dim })
            }
            _ => Err(serde::de::Error::custom(
                "table kind must be a parameter kind string or {\"level\":{\"dim\":...}}",
            )),
        }
    }
}

/// A table declaration: indexed scalar values, variable-length lists, or
/// compile-time `level(DIM)` classification maps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableDecl {
    pub name: String,
    pub axes: Vec<TableAxis>,
    pub kind: TableKind,
    pub unit: Option<UnitLit>,
    pub cell: CellCount,
    /// An inline literal, or the call that reads the table from a file.
    pub value: DeclaredExpr,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// One axis a table is indexed by: its label (for file headers and named
/// lookups) and its declared dimension.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableAxis {
    pub label: String,
    pub dim: String,
}

/// A `forcing` declaration: a function of time supplied to the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeInputDecl {
    pub name: String,
    pub indices: Vec<IndexBinding>,
    /// The forcing kind as written: `interpolated`, `sinusoidal`, ...
    pub kind: String,
    pub unit: UnitLit,
    pub args: Vec<TimeInputArg>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// One named argument of a `forcing` declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeInputArg {
    pub name: String,
    pub value: TimeInputValue,
}

/// The value of a forcing argument. A quoted string names something outside
/// the model (a file path, a file column); a bare expression names something
/// inside it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum TimeInputValue {
    Str { value: String },
    Expr { value: DeclaredExpr },
}

/// Whether a `noise {}` declaration defines an independent family of drivers
/// (via index binders) or a joint correlated process (via output axes and a
/// variance-allocation table).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum NoiseForm {
    Independent { indices: Vec<IndexBinding> },
    Correlated { axes: Vec<String>, fractions: String },
}

/// An entry of a `noise {}` block: a shared or correlated environmental
/// stochasticity process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoiseDecl {
    pub name: String,
    pub form: NoiseForm,
    /// The noise process constructor as written: `gamma_white_noise`.
    pub kind: String,
    pub intensity: DeclaredExpr,
    /// The expanded noise driver names this declaration produced. `None`:
    /// not recorded.
    pub expands_to: Option<Vec<String>>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// An entry of a `timepoints {}` block: a named instant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimepointDecl {
    pub name: String,
    pub time: DeclaredExpr,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

// ── Transitions ─────────────────────────────────────────────────────────────

/// A transition declaration: individuals moving from source compartments to
/// destinations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransitionDecl {
    pub name: String,
    pub indices: Vec<IndexBinding>,
    pub from: Vec<StoichRef>,
    pub to: Destination,
    pub dynamics: Dynamics,
    pub guard: Option<Guard>,
    /// The `#[lineage]` attribute.
    pub lineage: bool,
    /// The expanded transition names this declaration produced. `None`:
    /// not recorded.
    pub expands_to: Option<Vec<String>>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// A compartment in a transition's source or destination.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoichRef {
    pub compartment: String,
    pub indices: Vec<IndexItem>,
}

/// Where a transition sends the individuals it moves.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Destination {
    /// `A + B`: each compartment gains one.
    Sum { compartments: Vec<StoichRef> },
    /// `{ A : w_A, B : w_B }`: a probabilistic branch.
    Branch { arms: Vec<BranchArm> },
}

/// One arm of a probabilistic branch: a destination and its weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchArm {
    pub to: StoichRef,
    pub weight: DeclaredExpr,
}

/// How a transition fires: at a rate (`@ rate`) or through a staged
/// residence law (`via law(...)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Dynamics {
    Rate { rate: DeclaredExpr },
    /// A staged residence, with the law's keyword arguments as written.
    Via { law: String, args: Vec<Arg> },
}

/// An ODE equation: the derivative of one compartment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OdeDecl {
    pub compartment: String,
    pub derivative: DeclaredExpr,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// An entry of a `balance {}` block: a compartment set to an expression of
/// the others.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BalanceDecl {
    pub compartment: String,
    pub expr: DeclaredExpr,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

// ── Initial conditions ──────────────────────────────────────────────────────

/// An initial condition: the starting value of one compartment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialDecl {
    pub compartment: String,
    /// Positional indices: `S[child]`.
    pub indices: Vec<IndexItem>,
    /// Loop binders: `[p in patch]`.
    pub bindings: Vec<IndexBinding>,
    pub value: InitialValue,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// How an initial value is given: computed (`S = N0 - I`) or drawn once per
/// particle (`I ~ poisson(...)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum InitialValue {
    Expr { value: DeclaredExpr },
    Law { law: Distribution },
}

/// A distribution call: an observation likelihood or an initial-value law.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Distribution {
    pub family: Family,
    pub args: Vec<Arg>,
}

/// A distribution family a likelihood or an initial-value law names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    NegBinomial,
    Poisson,
    Normal,
    Binomial,
    BetaBinomial,
    Beta,
    Bernoulli,
    ZeroInflatedNegBinomial,
}

// ── Observations ────────────────────────────────────────────────────────────

/// One stream-local accumulated flow binding (`let x = incidence(...)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObsFlowLet {
    pub name: String,
    pub indices: Vec<IndexBinding>,
    pub body: DeclaredExpr,
}

/// An observation stream: its data source, the model quantity it measures
/// and its likelihood.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationDecl {
    pub name: String,
    pub indices: Vec<IndexBinding>,
    /// `from <label>`: the data source key. `None` means the stream name.
    pub source: Option<String>,
    pub columns: Vec<ObsColumn>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flow_lets: Vec<ObsFlowLet>,
    pub measurement: Measurement,
    pub projection: Option<Projection>,
    /// `emit_schedule`: when a simulation writes synthetic rows. Never read
    /// by a fit.
    pub emit_schedule: Option<ScheduleCore>,
    pub covers: Option<Covers>,
    /// The expanded observation-model names this declaration produced. `None`:
    /// not recorded.
    pub expands_to: Option<Vec<String>>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// One column of an observation stream's data, and what it holds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObsColumn {
    pub name: String,
    pub role: ColumnRole,
}

/// What an observation data column holds: the time, a dimension level, a
/// value of a declared kind, or a bound of a reporting window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ColumnRole {
    Time,
    Dim { dim: String },
    Value { kind: ParamKind },
    WindowStart,
    WindowStop,
}

/// An observation stream's likelihood: the data column it scores and its
/// distribution, `<scored column> ~ family(kw = v, ...)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Measurement {
    pub scored: String,
    pub likelihood: Distribution,
}

/// The model quantity an observation stream measures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Projection {
    /// The accumulated flow of a transition.
    Incidence { transition: String, indices: Vec<IndexItem> },
    Derived { value: DeclaredExpr },
}

/// A schedule of times: a regular period (`every = E`) or a list
/// (`at = [...]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ScheduleCore {
    Every { every: DeclaredExpr },
    At { times: Vec<DeclaredExpr> },
}

/// The span of time each observation row reports on,
/// `covers = day(t) | starting_on(t, d) | ending_on(t, d)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Covers {
    /// The form name as written.
    pub form: String,
    /// The time column named in the call.
    pub column: String,
    /// Absent for `day(t)`.
    pub span: Option<DeclaredExpr>,
}

// ── Interventions, events, reactive interventions ───────────────────────────

/// An entry of an `interventions` or an `events` block; the two share a form.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InterventionDecl {
    pub name: String,
    pub indices: Vec<IndexBinding>,
    pub actions: Vec<Action>,
    pub schedule: Schedule,
    pub guard: Option<Guard>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// A state change an intervention or event makes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    /// `transfer(fraction =, count =, from =, to =)`, as written.
    Transfer { args: Vec<Arg> },
    Set { compartment: String, indices: Vec<IndexItem>, value: DeclaredExpr },
    Add { compartment: String, indices: Vec<IndexItem>, count: DeclaredExpr },
    /// `advance(DIM)` in an `events {}` block (schema v2).
    Advance { dim: String },
}

/// When an intervention or event fires.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Schedule {
    AtTimes { times: Vec<DeclaredExpr> },
    /// A list expression given directly to `at`: `at summer_start`,
    /// `at campaigns[p]`, or `at date_range(...)`.
    AtList { list: DeclaredExpr },
    /// The two optional bounds are boxed to keep the variants near one size;
    /// boxing does not change the serialized form.
    Recurring { every: DeclaredExpr, from: Option<Box<DeclaredExpr>>, to: Option<Box<DeclaredExpr>> },
    EveryAtDay { period: DeclaredExpr, at_day: DeclaredExpr },
}

/// A reactive intervention: an action taken when a condition on the state
/// holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReactiveDecl {
    pub name: String,
    pub indices: Vec<IndexBinding>,
    pub when: TriggerPred,
    pub after: Option<DeclaredExpr>,
    pub once: Option<DeclaredExpr>,
    pub cooldown: Option<DeclaredExpr>,
    pub action: Action,
    pub guard: Option<Guard>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// The condition a reactive intervention fires on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum TriggerPred {
    Atom { value: DeclaredExpr },
    And { lhs: Box<TriggerPred>, rhs: Box<TriggerPred> },
    Or { lhs: Box<TriggerPred>, rhs: Box<TriggerPred> },
    Not { arg: Box<TriggerPred> },
}

// ── Scenarios, simulation, output ───────────────────────────────────────────

/// A named scenario: a set of changes to the baseline model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioDecl {
    pub name: String,
    pub fields: Vec<ScenarioField>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// One entry of a scenario.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ScenarioField {
    Label { text: String },
    Enable { names: Vec<String> },
    Disable { names: Vec<String> },
    Set { values: Vec<Assign> },
    Scale { values: Vec<Assign> },
    Compose { names: Vec<String> },
    TEnd { value: DeclaredExpr },
    Extends { parent: String },
}

/// `name = value` inside a scenario's `set` or `scale`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assign {
    pub name: String,
    pub value: DeclaredExpr,
}

/// The `simulate {}` block: the run's time span and integration settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimulationDecl {
    pub from: DeclaredExpr,
    pub to: DeclaredExpr,
    pub dt: Option<DeclaredExpr>,
    /// `rk4` or `rk45`, as written.
    pub integrator: Option<String>,
    pub atol: Option<DeclaredExpr>,
    pub rtol: Option<DeclaredExpr>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// The `output {}` block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputDecl {
    pub trajectories: Option<TrajectoryOutput>,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// When trajectory rows are written, and in what format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryOutput {
    pub schedule: ScheduleCore,
    pub format: String,
}

// ── Reporting ───────────────────────────────────────────────────────────────

/// A generated quantity: a named expression reported from a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantityDecl {
    pub name: String,
    pub indices: Vec<IndexBinding>,
    pub body: DeclaredExpr,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}

/// A contrast: a named expression over the members of other runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContrastDecl {
    pub name: String,
    pub body: DeclaredExpr,
    /// The declaration exactly as its author wrote it; see [`SourceText`].
    pub source_text: SourceText,
}
