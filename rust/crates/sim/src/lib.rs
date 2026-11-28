pub mod config;
pub mod error;
pub mod state;
pub mod time;
pub mod compiled_model;
pub mod bspline;           // shared B-spline span evaluator
pub mod spline_penalty;    // curvature penalty and whitening for `smooth`
pub mod periodic_bspline;  // periodic B-spline forcing evaluator
pub mod forcing_range;     // a forcing's defined range, and evaluations outside it (docs/engineering/forecasting.md §1.7)
pub mod propensity;
pub mod resolved_expr;
pub mod quantity;  // generated-quantities evaluator
pub mod flat_eval;
pub mod eval_stats;
pub mod trace;     // env-gated developer traces: the one place the engine writes to stderr
pub mod run_notes; // what a run met that the user is told once: recorded, said by the command
pub mod boundary_times;
pub mod output;
pub mod rng;
pub mod schedule;
pub mod ode_integrator;
pub mod gillespie;
pub mod chain_binomial;
pub mod ode;
pub mod intervention;
pub mod lifecycle;
pub mod effects;
pub mod effect_plan;
pub mod reactive;   // reactive trigger evaluator and agenda
pub mod simulate;
pub mod transition_diagnostics;
pub mod inference;

pub use config::{GillespieConfig, ChainBinomialConfig, OdeConfig, SimConfig};
pub use error::{SimError, CollapseKind, NegativeCountCause};
pub use state::{IntState, RealState, FlowVec, Flows, Snapshot, Trajectory};
pub use compiled_model::{CompiledModel, EvalSettings};
pub use simulate::Simulate;
pub use gillespie::GillespieSim;
pub use chain_binomial::ChainBinomialSim;
pub use ode::OdeSim;
pub use transition_diagnostics::{TransitionDiagnostics, write_tsv as write_diagnostics_tsv, never_fired};

// ── Backend capability constraints ────────────────────────────────────────

bitflags::bitflags! {
    /// Model features that constrain which backends can run a model.
    /// The `CompiledModel` declares what it requires; each backend declares
    /// what it provides.  Mismatch → hard error at dispatch time.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Capabilities: u32 {
        /// Transitions with `overdispersion` (NegBinomial draws).
        /// Supported by chain-binomial, not Gillespie or ODE.
        const OVERDISPERSION    = 1 << 0;
        /// Real-valued compartments with explicit ODE equations (PDMP).
        const REAL_COMPARTMENTS = 1 << 1;
        /// A `balance { ... }` block: one compartment is set to the residual
        /// of the population after all transitions and events of a step have
        /// fired. The firing semantics differ across backends (Gillespie
        /// has no substep; ODE conserves algebraically), so balance is a
        /// chain-binomial-only construct. Gillespie and ODE refuse the model
        /// at dispatch; ignoring the block there would give a different
        /// trajectory on each backend without a warning.
        const BALANCE           = 1 << 2;
        /// Individual sampling and lineage tracking. Declared by backends
        /// that can attach a `TransitionObserver` to the event loop and emit
        /// a line list. Gillespie and chain-binomial declare it; ODE does not,
        /// since it has no individuals.
        ///
        /// Unlike the flags derived from the IR, this one is not derived by
        /// `CompiledModel::required_capabilities()`: a model carrying
        /// `#[lineage]` annotations runs identically with or without
        /// tracking. The requirement arises only when lineage recording is
        /// requested, so the CLI checks
        /// `backend.capabilities().contains(LINEAGES)` at that request.
        const LINEAGES          = 1 << 3;
        /// A transition rate references the runtime substep `dt`
        /// (`Expr::Dt`). The value is meaningful only on a backend that
        /// realizes a substep length and passes it in `EvalCtx.dt`:
        /// chain-binomial (`StepClock` substeps) and ODE (RK4 flow
        /// accumulation at the realized `dt_actual`) both do. Gillespie's
        /// SSA loop has no substep and evaluates `Expr::Dt` as the nominal
        /// `simulation.dt`, or 1.0 when that is unset (`gillespie.rs`), so a
        /// rate written against `dt` would take a different value there and
        /// the trajectory would differ by backend without a warning.
        /// Gillespie therefore does not declare it and refuses the model at
        /// dispatch.
        const RUNTIME_DT        = 1 << 4;
        /// The model carries a reactive (state- or observation-triggered)
        /// fire source (`fire = Reactive(..)`). Only the forward
        /// chain-binomial backend declares this capability: it runs the
        /// reactive agenda (`reactive::ReactiveAgenda`). Every other backend,
        /// and every inference method, fails the capability check at
        /// dispatch with a message naming the feature; dropping the policy
        /// would run a different model. Derived from the IR by
        /// `CompiledModel::required_capabilities()`.
        const REACTIVE_INTERVENTIONS = 1 << 5;
        /// A transition rate reads `t`, a forcing or a real compartment,
        /// directly or through a binding, so it changes between transition
        /// events. Chain-binomial re-evaluates every rate each step and ODE
        /// integrates through the change; both declare this. Gillespie draws
        /// each waiting time from the total rate at the start of the wait,
        /// which is the exact law only when every rate is constant until the
        /// next event, so it does not declare it. Derived from the rate ASTs by
        /// `CompiledModel::required_capabilities()`.
        const TIME_VARYING_RATES = 1 << 6;
    }
}

pub mod lineage;
