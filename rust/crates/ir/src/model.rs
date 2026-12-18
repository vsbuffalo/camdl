use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use crate::Differentiate;
use crate::{
    contrast::Contrast,
    expr::Expr,
    intervention::Intervention,
    observation::{
        BinomialLikelihood, NegBinomialLikelihood, NormalLikelihood, ObservationModel,
        PoissonLikelihood,
    },
    ode_equation::OdeEquation,
    parameter::Parameter,
    quantity::Quantity,
    table::Table,
    time_func::TimeFunction,
    transition::{NoiseProcess, Transition},
};

fn default_time_unit() -> String { "days".to_string() }

/// ODE integrator selection. `Rk45` carries its adaptive tolerances, so
/// tolerances without rk45, or rk4 with tolerances, are not representable.
/// Serializes internally tagged: `{"method":"rk4"}` /
/// `{"method":"rk45","atol":…,"rtol":…}`; omitted from the simulation config
/// at the `Rk4` default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum Integrator {
    /// Fixed-step classic RK4 (the default).
    #[default]
    Rk4,
    /// Adaptive Dormand–Prince RK4(5). `atol`/`rtol` are dimensionless; `None` →
    /// the runtime's default (`DEFAULT_ATOL`, `DEFAULT_RTOL` in
    /// `sim/src/ode.rs`).
    Rk45 {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        atol: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rtol: Option<f64>,
    },
}

fn is_default_integrator(i: &Integrator) -> bool { matches!(i, Integrator::Rk4) }

// ── Compartment ───────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompartmentKind {
    Integer,
    Real,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Compartment {
    pub name: String,
    pub kind: CompartmentKind,
}

/// A derived compartment (`R : derived = expr`): a conceptual population-valued
/// compartment defined algebraically over simulated state, time, forcings and
/// parameters, never occupying independent simulator state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DerivedCompartment {
    pub name: String,
    pub expr: Expr,
}

// ── Initial conditions ────────────────────────────────────────────────────────

/// A law an integer compartment's initial count is drawn from.
///
/// The argument structs are the observation ones ([`PoissonLikelihood`] and
/// friends), reused deliberately — but **not** the [`Likelihood`] enum, which
/// would make `bernoulli` or `beta` on a count compartment representable.
/// Each argument is a [`Diffable`]: the expression paired with its
/// per-parameter classified `∂arg/∂θ` from the OCaml autodiff pass, which is
/// what makes a law's density gradient correct by construction rather than by
/// hand. `BinomialLikelihood::n` carries the `#[differentiate(skip)]` seal
/// ("must be θ-independent"), so a `n` that moved with θ is a compile-time
/// refusal here too, not a silently dropped `∂n/∂θ`.
///
/// `NegBinomial` ships beside `Poisson` rather than after it: introduction
/// counts are clustered rather than Poisson (Lloyd-Smith, Schreiber, Kopp &
/// Getz 2005, *Nature* 438:355–359, doi:10.1038/nature04153), and NegBinomial
/// contains Poisson as `dispersion → ∞`.
///
/// [`Likelihood`]: crate::observation::Likelihood
/// [`Diffable`]: crate::deriv::Diffable
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Differentiate)]
#[serde(rename_all = "snake_case")]
pub enum InitCountLaw {
    Poisson(PoissonLikelihood),
    Binomial(BinomialLikelihood),
    NegBinomial(NegBinomialLikelihood),
}

/// A law a real compartment's initial value is drawn from. Real compartments
/// hold a continuous quantity (a reservoir, a concentration), so the count
/// laws are not admissible and vice versa — [`CompartmentKind`] selects the
/// admissible set at construction, which is why these are two enums and not
/// one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Differentiate)]
#[serde(rename_all = "snake_case")]
pub enum InitRealLaw {
    Normal(NormalLikelihood),
}

/// What one compartment's initial value is.
///
/// Not `#[derive(Differentiate)]`: `Deterministic(Expr)` is not a
/// differentiable-argument carrier, and a uniform `diffables()` over the whole
/// spec would present an init RHS as if it were a likelihood argument. The two
/// law enums carry the derive; a consumer that wants every `Diffable` matches
/// the variant first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InitSpec {
    /// `S = N0 - I`: an expression over constants, parameters and other
    /// compartments' initial values. Whether it happens to be constant is a
    /// runtime build detail, not a distinction the IR draws.
    Deterministic(Expr),
    /// `I ~ poisson(rate = I0)` on an integer compartment.
    Count(InitCountLaw),
    /// `V ~ normal(mean = v0, sd = s)` on a real compartment.
    Real(InitRealLaw),
}

impl InitCountLaw {
    /// The snake_case family name, matching the `serde` variant tag and the
    /// DSL's distribution keyword.
    pub fn name(&self) -> &'static str {
        match self {
            InitCountLaw::Poisson(_) => "poisson",
            InitCountLaw::Binomial(_) => "binomial",
            InitCountLaw::NegBinomial(_) => "neg_binomial",
        }
    }
}

impl InitRealLaw {
    /// The snake_case family name, matching the `serde` variant tag and the
    /// DSL's distribution keyword.
    pub fn name(&self) -> &'static str {
        match self {
            InitRealLaw::Normal(_) => "normal",
        }
    }
}

impl InitSpec {
    /// Every expression this spec evaluates, in argument order.
    ///
    /// Dependency extraction ([`crate::init_order`]) walks **all** of them, not
    /// just the mean: a `binomial(n = N0 - R, p = ...)` reads `R`'s seeded value
    /// through `n`, so `n` is a real edge in the init DAG even though it
    /// contributes to the mean only as a factor.
    pub fn exprs(&self) -> Vec<&Expr> {
        match self {
            InitSpec::Deterministic(e) => vec![e],
            InitSpec::Count(InitCountLaw::Poisson(l)) => vec![&l.rate.expr],
            InitSpec::Count(InitCountLaw::Binomial(l)) => vec![&l.n, &l.p.expr],
            InitSpec::Count(InitCountLaw::NegBinomial(l)) => {
                vec![&l.mean.expr, &l.dispersion.expr]
            }
            InitSpec::Real(InitRealLaw::Normal(l)) => vec![&l.mean.expr, &l.sd.expr],
        }
    }

    /// The expression whose value is this compartment's **mean** initial value —
    /// what the deterministic paths (the ODE skeleton, `render`, the pre-flight
    /// state) start from, and what the `∂init/∂θ` forward-sensitivity seed
    /// (`ic_grad`) differentiates.
    ///
    /// Owned rather than borrowed because `binomial(n, p)` has mean `n·p`,
    /// which is not a subexpression of the spec.
    pub fn mean_expr(&self) -> Expr {
        match self {
            InitSpec::Deterministic(e) => e.clone(),
            InitSpec::Count(InitCountLaw::Poisson(l)) => l.rate.expr.clone(),
            InitSpec::Count(InitCountLaw::Binomial(l)) => {
                Expr::bin_op(crate::expr::BinOp::Mul, l.n.clone(), l.p.expr.clone())
            }
            InitSpec::Count(InitCountLaw::NegBinomial(l)) => l.mean.expr.clone(),
            InitSpec::Real(InitRealLaw::Normal(l)) => l.mean.expr.clone(),
        }
    }

    /// The distribution keyword, or `None` for a deterministic entry. Used by
    /// diagnostics that name the law the author wrote.
    pub fn law_name(&self) -> Option<&'static str> {
        match self {
            InitSpec::Deterministic(_) => None,
            InitSpec::Count(l) => Some(l.name()),
            InitSpec::Real(l) => Some(l.name()),
        }
    }

    /// Whether this entry is drawn (a law) rather than computed (an
    /// expression). The predicate the sampler, the density and the gradient
    /// all branch on, so they cannot disagree about which entries are random.
    pub fn is_law(&self) -> bool { self.law_name().is_some() }
}

/// One spec per compartment, keyed by expanded compartment name.
///
/// **Ordered.** The JSON object's key order is the model's declaration order,
/// preserved on both sides (OCaml association list, Rust `IndexMap`) and folded
/// into the model's content hash. The runtime evaluates the entries in
/// *dependency* order — an entry may read another compartment's initial value —
/// which `CompiledModel::new` derives by topologically sorting this map;
/// declaration order is the tie-break between independent entries.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct InitialConditions(pub indexmap::IndexMap<String, InitSpec>);

/// Order-**sensitive**, unlike the `IndexMap` equality it wraps.
///
/// `IndexMap`'s own `PartialEq` compares entry sets and ignores order. That is
/// the wrong contract here: the order is folded into the model's content hash
/// (see the `ContentAddressed` impl in `model_hash`), so an order-blind `==` would
/// let two models compare equal and key differently — and a serialization
/// round-trip that silently lost the order would pass an `assert_eq!(model,
/// reparsed)` while every stored run under it moved.
impl PartialEq for InitialConditions {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len() && self.0.iter().eq(other.0.iter())
    }
}

impl InitialConditions {
    /// Deterministic literals — `[("S", 999.0), ("I", 1.0)]`.
    ///
    /// **The iteration order of `entries` becomes the declaration order**, which
    /// is folded into the model's content hash and is the runtime's tie-break
    /// between independent entries. Pass an ordered source (an array, a `Vec`);
    /// a `HashMap` compiles but gives a different key on every run for any model
    /// whose identity is compared.
    pub fn constants(entries: impl IntoIterator<Item = (String, f64)>) -> Self {
        InitialConditions(
            entries
                .into_iter()
                .map(|(k, v)| (k, InitSpec::Deterministic(Expr::const_(v))))
                .collect(),
        )
    }

    /// Deterministic expressions — `[("S", N0 - I)]`. Same ordering contract as
    /// [`Self::constants`].
    pub fn exprs(entries: impl IntoIterator<Item = (String, Expr)>) -> Self {
        InitialConditions(
            entries
                .into_iter()
                .map(|(k, e)| (k, InitSpec::Deterministic(e)))
                .collect(),
        )
    }

    pub fn is_empty(&self) -> bool { self.0.is_empty() }
    pub fn len(&self) -> usize { self.0.len() }

    /// Iterate `(compartment, spec)` in declaration order.
    pub fn iter(&self) -> indexmap::map::Iter<'_, String, InitSpec> { self.0.iter() }
}

impl<'a> IntoIterator for &'a InitialConditions {
    type Item = (&'a String, &'a InitSpec);
    type IntoIter = indexmap::map::Iter<'a, String, InitSpec>;
    fn into_iter(self) -> Self::IntoIter { self.0.iter() }
}

// ── Output ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegularOutputSchedule {
    /// The output grid's start, baked from the model's `simulate { from }` —
    /// NaN while that start is an unresolved anchor (see
    /// [`crate::anchor::null_as_nan`]).
    #[serde(with = "crate::anchor::null_as_nan")]
    pub start: f64,
    pub step:  f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputSchedule {
    Regular(RegularOutputSchedule),
    AtTimes(Vec<f64>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutputConfig {
    pub times:        OutputSchedule,
    pub trajectory:   bool,
    pub observations: bool,
}

// ── Simulation config ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulationConfig {
    /// The simulation start. `null_as_nan` for the same reason as `t_end`: an
    /// unresolved anchored start (`simulate { from = first_obs }`) travels as
    /// JSON `null`.
    #[serde(with = "crate::anchor::null_as_nan")]
    pub t_start:        f64,
    /// The simulation horizon. Encoded through `null_as_nan` because an
    /// unresolved anchored horizon travels as JSON `null`: JSON has no NaN
    /// literal, and a finite sentinel number would not do (two sentinels
    /// compare equal).
    #[serde(with = "crate::anchor::null_as_nan")]
    pub t_end:          f64,
    pub dt:             Option<f64>,
    pub rng_seed:       Option<i64>,
    /// ODE integrator and, for rk45, its adaptive tolerances. Omitted from the
    /// JSON at the `Rk4` default, so a missing field reads as `Rk4`.
    #[serde(default, skip_serializing_if = "is_default_integrator")]
    pub integrator:     Integrator,
    /// `simulate { to = last_obs + 4 'weeks }` — an observation-anchored
    /// horizon whose value is not known until a run binds its data.
    ///
    /// This field is the unresolved marker. While it is `Some`, `t_end`
    /// carries `f64::NAN`, so every equality-based horizon guard fails closed
    /// instead of passing on a coincidence: two placeholder horizons that
    /// compared equal would let a guard accept a horizon nobody resolved. The
    /// runtime resolver substitutes the resolved time into `t_end` and clears
    /// this, and `CompiledModel::new`, which every path that runs a model goes
    /// through, refuses a model that still carries it. `None` for a literal
    /// horizon, and then omitted from the JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_end_anchor:   Option<crate::anchor::AnchoredTime>,
    /// `simulate { from = first_obs - 7 'days }` — an observation-anchored
    /// start. Same contract as [`Self::t_end_anchor`]: while it is `Some`,
    /// `t_start` is NaN, and so is every start the compiler derived from it
    /// (the regular output and emit schedules, a recurring schedule that
    /// declares no `from`). The runtime resolver writes the resolved start
    /// into all of them and clears this field (`cli` `obs_anchor`), and
    /// `CompiledModel::new` refuses a model that still carries it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_start_anchor: Option<crate::anchor::AnchoredTime>,
}

impl SimulationConfig {
    /// Restores the "unresolved means not a usable number" invariant after
    /// decoding. JSON has no NaN literal, so an anchored horizon travels as
    /// `null` (see `serde.ml`); this turns it back into NaN, from the anchor's
    /// presence rather than from whatever the file happened to say.
    /// Enforcing it here means a hand-edited or third-party IR cannot present a
    /// usable horizon alongside an unresolved anchor.
    fn restore_unresolved_horizon(&mut self) {
        if self.t_end_anchor.is_some() {
            self.t_end = f64::NAN;
        }
        if self.t_start_anchor.is_some() {
            self.t_start = f64::NAN;
        }
    }
}

// ── Presets ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    pub name:   String,
    pub label:  String,
    pub params: HashMap<String, f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub enable:  Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disable: Vec<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub scale:   HashMap<String, f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compose: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_end:  Option<f64>,
    /// A preset's own anchored horizon. Same contract as
    /// [`SimulationConfig::t_end_anchor`] — while this is `Some`, `t_end` is
    /// `Some(NAN)`, and the resolver clears it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_end_anchor: Option<crate::anchor::AnchoredTime>,
}

impl Preset {
    /// See [`SimulationConfig::restore_unresolved_horizon`]. A preset's `t_end`
    /// is optional, so `null` is ambiguous on its own — an anchored horizon and
    /// "declares no horizon" both write it. The anchor field disambiguates.
    fn restore_unresolved_horizon(&mut self) {
        if self.t_end_anchor.is_some() {
            self.t_end = Some(f64::NAN);
        }
    }
}

// ── Model structure ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dimension {
    pub name:   String,
    pub values: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelStructure {
    pub dimensions:               Vec<Dimension>,
    pub compartment_dims:         HashMap<String, Vec<String>>,
    pub base_compartments:        Vec<String>,
    pub transmission_transitions: Vec<String>,
    pub infectious_compartments:  Vec<String>,
}

// ── Balance constraint ───────────────────────────────────────────────────────

/// A balance constraint forces one compartment to absorb demographic residuals.
/// After all transitions and interventions, the target compartment is overwritten
/// with the value of the expression (typically `pop(t) - S - E - I`).
///
/// This matches pomp's `R = nearbyint(pop) - S - E - I` pattern for models
/// where the population trajectory is externally specified and the demographic
/// rates don't exactly reproduce it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BalanceSpec {
    pub target: String,
    pub expr: Expr,
}

// ── Top-level model ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Model {
    pub name:               String,
    pub version:            String,
    #[serde(default = "default_time_unit")]
    pub time_unit:          String,
    pub description:        Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin:             Option<String>,
    /// Compiler-derived proleptic-Gregorian day number of `origin`. The
    /// runtime reads this so it does not re-parse the origin string. Derived
    /// by the OCaml compiler with the same `days_of_date` the `date()` literal
    /// path uses; `caltime::rata_die` is its Rust mirror. `None` when no
    /// `origin` is declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_rata_die:    Option<i64>,
    pub compartments:       Vec<Compartment>,
    /// Conceptual population-valued compartments defined algebraically
    /// (`R : derived = expr`). Omitted from the JSON when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derived_compartments: Vec<DerivedCompartment>,
    pub transitions:        Vec<Transition>,
    /// Environmental stochasticity processes declared in `noise {}`, whose
    /// output drivers are referenced by [`crate::transition::DrawMethod::SharedOverdispersed`].
    /// Omitted from the JSON when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub noise_processes:    Vec<NoiseProcess>,
    pub ode_equations:      Vec<OdeEquation>,
    pub time_functions:     Vec<TimeFunction>,
    pub tables:             Vec<Table>,
    pub interventions:      Vec<Intervention>,
    pub observations:       Vec<ObservationModel>,
    pub parameters:         Vec<Parameter>,
    /// Model constants (typed constant `let`s), read through
    /// [`crate::expr::Expr::ConstRef`]. Not parameters. Omitted when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constants:          Vec<crate::parameter::Constant>,
    /// Declared fit reparameterizations (`reparameterizations { ... }`).
    /// Required field in IR 0.55+ (empty list when the model declares none).
    /// Excluded from the scientific model hash and the run store's model part.
    pub reparameterizations: Vec<crate::reparam::Reparameterization>,
    /// Shared per-coordinate bindings, topologically ordered (see
    /// [`Binding`]). Omitted from the JSON when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bindings:           Vec<Binding>,
    /// Bindings whose bodies read only parameters and tables, so they are
    /// constant along a trajectory; topologically ordered. Produced by the
    /// compiler's loop-invariant code motion (LICM) pass, run after autodiff
    /// and on by default (`--no-licm`, or `CAMDL_NO_LICM=1` from `camdl` to
    /// `camdlc`, disables it); empty when the pass is off or the model has
    /// nothing to hoist. Omitted from the JSON when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_eval_bindings:  Vec<Binding>,
    pub initial_conditions: InitialConditions,
    /// ∂(initial_state)/∂θ per initial-condition compartment — the
    /// forward-sensitivity seed `S(t_start)` for the ODE gradient, keyed
    /// `compartment → (param → DerivEntry)`. A `WrtParam` differentiation of the
    /// [`InitSpec::Deterministic`] expressions, each first closed over the other
    /// entries (`S = N0 - I` differentiates `I`'s own initial expression too,
    /// because the runtime evaluates the block in dependency order);
    /// parameter-keyed (hence [`crate::deriv::ParamGradMap`]), the `rate_grad`
    /// analogue for the IC map. Compartments whose initial value does not depend
    /// on any parameter are omitted, so a block of literals emits nothing.
    #[serde(default, skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub ic_grad:            std::collections::HashMap<String, crate::deriv::ParamGradMap>,
    pub output:             OutputConfig,
    pub simulation:         SimulationConfig,
    #[serde(default, rename = "scenarios")]
    pub presets:            Vec<Preset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_structure:    Option<ModelStructure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance:            Option<BalanceSpec>,
    /// Compartments whose individuals carry tracked IDs (the
    /// individual-sampling layer). Forward-reachable closure from
    /// `#[lineage]` event destinations ∪ parent pools. Empty when no
    /// `#[lineage]` annotations exist — the lineage subsystem is then
    /// statically inert. Cached here so the runtime does not recompute it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub identity_tracked_compartments: Vec<String>,
    /// Generated quantities: named reductions of what a simulation produces,
    /// reported and never scored. Omitted from the JSON when empty. Reporting
    /// only: neither the model hash nor a stored result's model digest covers
    /// it, so adding or editing a quantity changes no model identity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quantities: Vec<Quantity>,
    /// Counterfactual contrasts: named differences of two run-rooted operands
    /// (cases averted). Like `quantities`, reporting only and outside the
    /// model hash and the stored model digest. Omitted from the JSON when
    /// empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contrasts: Vec<Contrast>,
    /// Every `let` of the model, and every `--define` of the compile, lowered
    /// on its own for `camdl eval`. Reporting only: neither the model hash
    /// nor any stored part covers it, and the simulator does not read it.
    /// Omitted from the JSON when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lets: Vec<LetEntry>,
}

/// One `let`, or one cell of an indexed `let`, by the name `camdl eval`
/// accepts: the let's name, or a cell's name formed as a hoisted binding's
/// is (`N_young`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LetEntry {
    pub name: String,
    pub lowering: LetLowering,
}

/// What the compiler could make of a `let` lowered on its own, outside any
/// transition. Whether a lowered expression reads something only a running
/// simulation supplies is decided by [`crate::expr::run_state_read`], not
/// here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LetLowering {
    /// The body with every nested `let` inlined (no `BindingRef`, no
    /// `PerEvalRef`), before constant folding and loop-invariant hoisting.
    Lowered { expr: Expr },
    /// A shaped `let` (a literal with declared dimensions): a table of
    /// values, not a curve.
    Shaped { dims: Vec<String> },
    /// An indexed `let` whose body reads `index`, bound neither by its own
    /// binders nor by an enclosing `sum`: its value is defined only inside a
    /// transition that binds `index`.
    DependsOnUseSite { index: String },
    /// The body does not resolve on its own; the diagnostic's message. A
    /// `let` the model never uses is not resolved by the compile, so its
    /// errors surface only here.
    Unlowerable { message: String },
}

impl Model {
    /// The model constant named `name`, if there is one.
    pub fn constant(&self, name: &str) -> Option<&crate::parameter::Constant> {
        self.constants.iter().find(|c| c.name == name)
    }

    /// The hint for an external naming of a model constant — `--fixed`,
    /// `[fixed]`, `[estimate]`, `--sweep`, a scenario `set`, a draws column —
    /// which every such path refuses as an unknown parameter. `None` when
    /// `name` is not a constant of this model.
    pub fn constant_hint(&self, name: &str) -> Option<String> {
        self.constant(name).map(|c| format!(
            "`{n}` is a constant of the model (`let {n} : {k} = {v}`), not a parameter; \
             declare it in `parameters {{}}` to set it from outside",
            n = c.name, k = c.kind.as_str(), v = c.value))
    }

    /// The post-decode normalisation every IR load applies (see
    /// [`SimulationConfig::restore_unresolved_horizon`]). Idempotent, and a
    /// no-op for a model that declares no anchor.
    pub fn restore_unresolved_horizons(&mut self) {
        self.simulation.restore_unresolved_horizon();
        for p in &mut self.presets {
            p.restore_unresolved_horizon();
        }
    }
}

/// A model-level shared binding: a named value (e.g. N[l], I_agg[l],
/// spatial force F[l]) referenced by `Expr::BindingRef`, defined once instead of
/// inlined into every (patch,age) rate. Topologically ordered — a binding's body
/// may reference earlier bindings via `BindingRef`. Evaluated on-demand.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Binding {
    pub name: String,
    pub expr: Expr,
}

#[cfg(test)]
mod let_entry_serde_tests {
    use super::{LetEntry, LetLowering};
    use crate::expr::Expr;

    // Each variant in exactly the form `Serde.let_entry_to_json` writes.
    #[test]
    fn every_lowering_reads_the_form_the_compiler_writes() {
        let cases = [
            (r#"{"name":"x","lowering":{"lowered":{"expr":{"const":2.0}}}}"#,
             LetLowering::Lowered { expr: Expr::const_(2.0) }),
            (r#"{"name":"m","lowering":{"shaped":{"dims":["age","patch"]}}}"#,
             LetLowering::Shaped { dims: vec!["age".into(), "patch".into()] }),
            (r#"{"name":"w","lowering":{"depends_on_use_site":{"index":"b"}}}"#,
             LetLowering::DependsOnUseSite { index: "b".into() }),
            (r#"{"name":"u","lowering":{"unlowerable":{"message":"undeclared name 'q'"}}}"#,
             LetLowering::Unlowerable { message: "undeclared name 'q'".into() }),
        ];
        for (json, lowering) in cases {
            let e: LetEntry = serde_json::from_str(json).expect(json);
            assert_eq!(e.lowering, lowering, "{json}");
            assert_eq!(serde_json::to_string(&e).unwrap(), json);
        }
    }
}

#[cfg(test)]
mod integrator_serde_tests {
    use super::Integrator;

    // Pins the cross-language JSON contract for the tagged integrator — exactly
    // the forms the OCaml compiler emits (internally tagged on "method").
    #[test]
    fn integrator_tagged_json_roundtrips() {
        let cases = [
            (Integrator::Rk4, r#"{"method":"rk4"}"#),
            (Integrator::Rk45 { atol: None, rtol: None }, r#"{"method":"rk45"}"#),
            (
                Integrator::Rk45 { atol: Some(1e-8), rtol: Some(1e-6) },
                r#"{"method":"rk45","atol":1e-8,"rtol":1e-6}"#,
            ),
        ];
        for (val, json) in cases {
            assert_eq!(serde_json::to_string(&val).unwrap(), json, "serialize {val:?}");
            assert_eq!(
                serde_json::from_str::<Integrator>(json).unwrap(),
                val,
                "deserialize {json}"
            );
        }
    }

    #[test]
    fn integrator_rk45_partial_tolerances_parse() {
        // OCaml omits a None tolerance; the present one must still parse.
        let i: Integrator = serde_json::from_str(r#"{"method":"rk45","atol":1e-9}"#).unwrap();
        assert_eq!(i, Integrator::Rk45 { atol: Some(1e-9), rtol: None });
    }
}
