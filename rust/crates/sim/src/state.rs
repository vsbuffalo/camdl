/// Integer compartment state — one `i64` per integer compartment, in model order.
#[derive(Debug, Clone, PartialEq)]
pub struct IntState {
    pub counts: Vec<i64>,
}

impl IntState {
    pub fn new(n: usize) -> Self {
        IntState { counts: vec![0; n] }
    }

    pub fn from_vec(counts: Vec<i64>) -> Self {
        IntState { counts }
    }

    /// Clamp all components to ≥ 0 in-place.
    /// Returns the number of components that were clamped (0 = no violation).
    pub fn clamp_nonneg(&mut self) -> usize {
        let mut clamped = 0;
        for v in &mut self.counts {
            if *v < 0 {
                *v = 0;
                clamped += 1;
            }
        }
        clamped
    }

    /// The first negative count, as `(local_idx, value)`, without modifying
    /// the state. The caller turns it into `SimError::NegativeCount` with the
    /// cause that applies; clamping it to zero would hide a model or simulator
    /// fault and change the population.
    pub fn first_negative(&self) -> Option<(usize, i64)> {
        self.counts.iter()
            .enumerate()
            .find_map(|(i, &v)| if v < 0 { Some((i, v)) } else { None })
    }

    pub fn total(&self) -> i64 {
        self.counts.iter().sum()
    }
}

/// Real compartment state — one `f64` per real compartment, in model order.
#[derive(Debug, Clone, PartialEq)]
pub struct RealState {
    pub values: Vec<f64>,
}

impl RealState {
    pub fn new(n: usize) -> Self {
        RealState { values: vec![0.0; n] }
    }

    pub fn from_vec(values: Vec<f64>) -> Self {
        RealState { values }
    }

    /// Clamp all components to ≥ 0 in-place.
    /// Returns the number of components that were clamped.
    pub fn clamp_nonneg(&mut self) -> usize {
        let mut clamped = 0;
        for v in &mut self.values {
            if *v < 0.0 {
                *v = 0.0;
                clamped += 1;
            }
        }
        clamped
    }
}

/// Cumulative flow counters — one `u64` per transition, reset at each output boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct FlowVec {
    pub counts: Vec<u64>,
}

impl FlowVec {
    pub fn new(n: usize) -> Self {
        FlowVec { counts: vec![0; n] }
    }

    pub fn from_vec(counts: Vec<u64>) -> Self {
        FlowVec { counts }
    }

    pub fn reset(&mut self) {
        for v in &mut self.counts {
            *v = 0;
        }
    }

    pub fn add(&mut self, transition_idx: usize, n: u64) {
        self.counts[transition_idx] += n;
    }
}

/// Per-transition cumulative flow recorded on a [`Snapshot`].
///
/// Integer for the stochastic backends (Gillespie, chain-binomial): a flow is a
/// genuine count of fired events. Real for the ODE backend: a flow is the
/// continuous `rate·dt` accumulation, and rounding it to an integer would
/// zero out sub-unit flows: the regime of slow transitions such as TB
/// reactivation, where the deterministic likelihood would then be `-∞`. The
/// two backends produce different objects, so the type keeps them distinct
/// and the real one is never quantized through a `u64`.
#[derive(Debug, Clone, PartialEq)]
pub enum Flows {
    Int(Vec<u64>),
    Real(Vec<f64>),
}

impl Flows {
    pub fn len(&self) -> usize {
        match self {
            Flows::Int(v) => v.len(),
            Flows::Real(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Integer flows from a stochastic backend. Panics on `Real` (an ODE
    /// trajectory); callers that can observe either backend must match `Flows`
    /// explicitly rather than assume integer.
    pub fn as_int(&self) -> &[u64] {
        match self {
            Flows::Int(v) => v,
            Flows::Real(_) => panic!("Flows::as_int called on real (ODE) flows"),
        }
    }

    /// Real flows from the ODE backend. Panics on `Int` (a stochastic
    /// trajectory).
    pub fn as_real(&self) -> &[f64] {
        match self {
            Flows::Real(v) => v,
            Flows::Int(_) => panic!("Flows::as_real called on integer (stochastic) flows"),
        }
    }

    /// Numeric value of transition `i`'s flow as `f64` (integer flows widen
    /// losslessly). For backend-agnostic accumulators that span both kinds.
    pub fn value(&self, i: usize) -> f64 {
        match self {
            Flows::Int(v) => v[i] as f64,
            Flows::Real(v) => v[i],
        }
    }
}

/// A single recorded state snapshot at time `t`.
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub t: f64,
    pub int_state: IntState,
    pub real_state: RealState,
    /// Cumulative flows since the previous snapshot (or since t_start for the first).
    pub flows: Flows,
}

/// The full time series produced by a simulation run.
///
/// **Initial-row convention**, which any consumer that differences state
/// against flows relies on. Every writer of a `(state, flows)` trajectory must
/// emit the initial-condition row first: a snapshot at `t_start` carrying the
/// initial state and **zeroed** flows (no interval precedes `t_start`).
/// Subsequent rows carry the flows accumulated over the interval ending at
/// their time. This is exactly what makes the aggregate identity
/// `Σ flow_<tr> == −Δcompartment` hold over the whole path for a compartment
/// whose only dynamics are transitions (no events/balance touching it): the
/// first interval's flow gets its state decrement recorded against the true
/// initial value, not a post-first-substep one.
///
/// The three forward backends (`chain_binomial`, `gillespie`, `ode`) honour
/// this via the `if output_due_at { push t_start row; reset flows }` prologue
/// before their integration loop; the PGAS smoother honours it by prepending
/// the row in `PGASTrajectory::to_trajectory`. Dropping the `t_start` row gives
/// a wrong answer without an error: the per-step delta still reconciles, but
/// the aggregate is off by exactly the first interval's flow. A per-step check
/// does not see it; `tests/trajectory_flow_reconciliation.rs` does.
///
/// When no output is due at the run's start (an `at = [...]` schedule that
/// omits `t_start`), the initial row is not recorded, and the first row's flows
/// cover `[run start, its t)`. The backends record that start in
/// [`Trajectory::flow_origin`] so the period is never inferred from the row.
/// Sampled diagnostic recorded when a derived compartment (`R : derived = ...`)
/// evaluates to a negative or non-finite value at one or more recorded output
/// times. Derived compartments are never clamped or rounded; this diagnostic is
/// non-fatal and sampled at recorded output times only.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivedCompartmentDiagnostic {
    pub name: String,
    pub first_time: f64,
    pub first_value: f64,
    pub min_finite_value: Option<f64>,
    pub negative_count: usize,
    pub nonfinite_count: usize,
}

impl DerivedCompartmentDiagnostic {
    pub fn format_message(&self) -> String {
        let mut parts = Vec::new();
        if self.nonfinite_count > 0 {
            parts.push(format!("{} non-finite value(s)", self.nonfinite_count));
        }
        if self.negative_count > 0 {
            if let Some(min_v) = self.min_finite_value {
                parts.push(format!("{} negative value(s) (min = {min_v:.4})", self.negative_count));
            } else {
                parts.push(format!("{} negative value(s)", self.negative_count));
            }
        }
        format!(
            "derived compartment '{}' produced {} at recorded output times (first at t = {:.4}, value = {})",
            self.name,
            parts.join(" and "),
            self.first_time,
            self.first_value,
        )
    }
}

#[derive(Debug, Clone)]
pub struct Trajectory {
    pub snapshots: Vec<Snapshot>,
    /// Derived compartment values evaluated at each recorded output row
    /// (`derived_values[row][derived_idx]`). Empty when the model declares no
    /// derived compartments. Never rounded or clamped, and never part of
    /// `Snapshot::int_state`/`real_state` or exported/restarted simulator state.
    pub derived_values: Vec<Vec<f64>>,
    /// Sampled negativity / non-finite diagnostics collected at recorded output
    /// rows for derived compartments. Empty when every sampled value was finite
    /// and non-negative (or when the model has no derived compartments).
    pub derived_diagnostics: Vec<DerivedCompartmentDiagnostic>,
    /// The time the first row's flows began accumulating: the run's `t_start`,
    /// a restart origin (`--init-state`), or a contrast arm's fork time. Set by
    /// the forward backends; `None` for a trajectory assembled from rows alone
    /// (the PGAS smoother and the saved-path reader always carry the initial
    /// row, so for them the first row's own time is the start).
    pub flow_origin: Option<f64>,
    /// Per-transition firing diagnostics (populated by Gillespie; empty for chain-binomial).
    pub transition_diagnostics: Vec<crate::transition_diagnostics::TransitionDiagnostics>,
    /// Reactive-policy firings, the source of `reactive_log.tsv`.
    /// `Some` exactly when the run had an active reactive agenda (so the log is
    /// a declared artifact written even with zero firings); `None` when the
    /// model has no active reactive policy (no log artifact). The `Option`
    /// distinguishes "active, never crossed" from "no policy" — an empty `Vec`
    /// alone could not.
    pub reactive_log: Option<Vec<crate::reactive::ReactiveFiring>>,
}

impl Default for Trajectory {
    fn default() -> Self {
        Self::new()
    }
}

impl Trajectory {
    pub fn new() -> Self {
        Trajectory {
            snapshots: Vec::new(),
            derived_values: Vec::new(),
            derived_diagnostics: Vec::new(),
            flow_origin: None,
            transition_diagnostics: Vec::new(),
            reactive_log: None,
        }
    }

    pub fn push(&mut self, snap: Snapshot) {
        self.snapshots.push(snap);
    }

    /// The time the run began: where the first row's flows started
    /// accumulating. `flow_origin` when a backend recorded it, else the first
    /// row's own time (a trajectory whose first row is the initial row).
    pub fn run_start(&self) -> Option<f64> {
        self.flow_origin.or_else(|| self.snapshots.first().map(|s| s.t))
    }

    /// The half-open period each snapshot's `flows` were accumulated over,
    /// one per snapshot in order: `[previous snapshot's t, this t)`; the first
    /// row's period starts at [`Trajectory::run_start`] — for the
    /// initial-condition row, which no interval precedes, that is the empty
    /// `[t, t)`, whose flows are zero by the convention above. Trajectory
    /// writers take a flow row's period from this function and write it as
    /// `t_start`/`t_stop` beside `t`, so a flow is never labelled by one
    /// boundary alone.
    pub fn flow_periods(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        let mut prev: Option<f64> = self.run_start();
        self.snapshots.iter().map(move |s| {
            let start = prev.unwrap_or(s.t);
            prev = Some(s.t);
            (start, s.t)
        })
    }
}

