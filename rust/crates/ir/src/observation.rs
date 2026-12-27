use serde::{Deserialize, Serialize};
use crate::expr::Expr;
use crate::deriv::Diffable;
use crate::Differentiate;
use crate::parameter::ParamKind;

// ── Projection ────────────────────────────────────────────────────────────────

/// One named accumulated flow sum bound locally inside an observation stream
/// (`let adults = incidence(die_comm)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObsFlowBinding {
    pub name: String,
    pub flows: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Projection {
    CumulativeFlow(String),
    CurrentPop(String),
    CurrentPopSum(Vec<String>),
    DerivedExpr(Expr),
    // The model hash gives each variant a fixed index, written out in
    // `ContentAddressed for Projection` (`model_hash/impls.rs`); declaration
    // order here does not enter the hash.
    CumulativeFlowSum(Vec<String>),
    /// The ratio of two unit-weighted flow sums accumulated over the same row
    /// window: `Σ numerator / Σ denominator`, read when the window closes.
    /// Interval-valued; dimensionless. `NaN` when the denominator flow is 0.
    /// Each side is the object [`Projection::CumulativeFlowSum`] carries, and
    /// is never empty (the compiler refuses an empty side, E351; both
    /// validators refuse it again).
    FlowRatio { numerator: Vec<String>, denominator: Vec<String> },
    /// One or more named accumulated flow sums over the row's period,
    /// optionally combined by a scalar `projected` expression.
    FlowBindings {
        bindings: Vec<ObsFlowBinding>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        projected: Option<Expr>,
    },
}

/// Whether an observation stream measures a quantity accumulated over a
/// reporting *interval* (incidence) or sampled at an *instant* (prevalence).
///
/// This is a derived classification of [`Projection`], not a stored
/// field: every projection variant maps to exactly one kind (see
/// [`Projection::temporal_kind`]), so an independently-stored `kind` could
/// only ever *disagree* with the projection and would be an illegal state to
/// validate against. Code that needs the distinction (reset semantics,
/// missing-data handling, cadence) derives it; it is not serialized and does
/// not appear in the IR.
///
/// - [`Interval`](TemporalKind::Interval) — incidence: a flow accumulated
///   between observations. The accumulator resets on the reporting cadence.
/// - [`Instant`](TemporalKind::Instant) — prevalence: a function of state read
///   at the observation instant. No accumulation, no reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemporalKind {
    Interval,
    Instant,
}

impl Projection {
    /// Classify this projection as incidence ([`Interval`](TemporalKind::Interval))
    /// or prevalence ([`Instant`](TemporalKind::Instant)). Total over all
    /// variants, with no wildcard arm, so a new variant must be classified
    /// here.
    pub fn temporal_kind(&self) -> TemporalKind {
        match self {
            // incidence — cumulative flow over the reporting interval; a ratio
            // of two such flows is taken over the same interval
            Projection::CumulativeFlow(_)
            | Projection::CumulativeFlowSum(_)
            | Projection::FlowRatio { .. }
            | Projection::FlowBindings { .. } => TemporalKind::Interval,
            // prevalence — state read at the observation instant
            Projection::CurrentPop(_)
            | Projection::CurrentPopSum(_)
            | Projection::DerivedExpr(_) => TemporalKind::Instant,
        }
    }
}

// ── Likelihood ────────────────────────────────────────────────────────────────

// Each differentiable likelihood argument is a `Diffable`: its expression
// paired with its per-parameter classified gradient (`Grad | Unsupported`, a
// `DerivEntry`), populated by the OCaml autodiff pass. `n` (Binomial,
// BetaBinomial) is not a `Diffable`: it must be θ-independent and carries no
// gradient, so it is a bare `Expr` marked `#[differentiate(skip)]` (an
// unskipped non-`Diffable` field fails to compile).
//
// `#[derive(Differentiate)]` folds every `Diffable` field into `diffables()`, so
// the fit-time preflight and the model hash iterate the positions uniformly and
// a new argument cannot be left out. On the wire a `Diffable` field is the
// nested shape `{"mean": {"expr": …, "grad": …}}` (grad omitted when empty).

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Differentiate)]
pub struct PoissonLikelihood {
    pub rate: Diffable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Differentiate)]
pub struct NegBinomialLikelihood {
    pub mean:       Diffable,
    pub dispersion: Diffable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Differentiate)]
pub struct NormalLikelihood {
    pub mean: Diffable,
    pub sd:   Diffable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Differentiate)]
pub struct BinomialLikelihood {
    /// The number of trials. Must be θ-independent (a constant or an observed
    /// data column) — it is rounded to an integer, so it carries no gradient.
    #[differentiate(skip)]
    pub n: Expr,
    pub p: Diffable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Differentiate)]
pub struct BetaBinomialLikelihood {
    /// The number of trials. Must be θ-independent (see [`BinomialLikelihood::n`]).
    #[differentiate(skip)]
    pub n:     Expr,
    pub alpha: Diffable,
    pub beta:  Diffable,
}

/// Beta likelihood for a continuous proportion `x ∈ (0, 1)` (an observed rate,
/// coverage, or positivity given directly as a fraction — not a `k`-of-`n` count,
/// which is [`BetaBinomialLikelihood`]). Mean-linked like [`NegBinomialLikelihood`]:
/// the model predicts `mean` and `concentration` (φ) is the dispersion knob, with
/// shape parameters `α = mean·φ`, `β = (1 − mean)·φ`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Differentiate)]
pub struct BetaLikelihood {
    pub mean:          Diffable,
    pub concentration: Diffable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Differentiate)]
pub struct BernoulliLikelihood {
    pub p: Diffable,
}

/// Zero-inflated negative binomial: a structural-zero mass `pi` mixed with a
/// `NegBinomial(mean, dispersion)`. `P(Y=0) = pi + (1-pi)·f(0)`,
/// `P(Y=k>0) = (1-pi)·f(k)`.
///
/// All three arguments are `Diffable`. The mixture is differentiable in closed
/// form: with `w` the posterior probability that an observed zero is
/// structural, the `mean` and `dispersion` derivatives are `(1 - w)` times the
/// NegBinomial ones and `d/d(pi)` is `(1 - f(0))/S` at zero, `-1/(1 - pi)`
/// above it. See `zi_negbin_logpmf_grad` in `sim/src/inference/obs_loglik.rs`.
///
/// The surface is the `zero_inflated(base = neg_binomial(...), pi = ...)`
/// wrapper, desugared to this flat variant by the OCaml parser.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Differentiate)]
pub struct ZeroInflatedNegBinomialLikelihood {
    pub mean:       Diffable,
    pub dispersion: Diffable,
    pub pi:         Diffable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Differentiate)]
#[serde(rename_all = "snake_case")]
pub enum Likelihood {
    Poisson(PoissonLikelihood),
    NegBinomial(NegBinomialLikelihood),
    Normal(NormalLikelihood),
    Binomial(BinomialLikelihood),
    BetaBinomial(BetaBinomialLikelihood),
    Beta(BetaLikelihood),
    Bernoulli(BernoulliLikelihood),
    ZeroInflatedNegBinomial(ZeroInflatedNegBinomialLikelihood),
}

impl Likelihood {
    /// The snake_case family name (`"poisson"`, `"neg_binomial"`, …), matching
    /// the `serde` variant tag. Used to label a stream's likelihood in the
    /// machine-readable observation schema without re-deriving the mapping at
    /// each call site.
    pub fn name(&self) -> &'static str {
        match self {
            Likelihood::Poisson(_)      => "poisson",
            Likelihood::NegBinomial(_)  => "neg_binomial",
            Likelihood::Normal(_)       => "normal",
            Likelihood::Binomial(_)     => "binomial",
            Likelihood::BetaBinomial(_) => "beta_binomial",
            Likelihood::Beta(_)         => "beta",
            Likelihood::Bernoulli(_)    => "bernoulli",
            Likelihood::ZeroInflatedNegBinomial(_) => "zero_inflated_neg_binomial",
        }
    }
}

// ── Observation schedule ──────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegularSchedule {
    /// The emit grid's start, baked from the model's `simulate { from }` — NaN
    /// while that start is an unresolved anchor (see
    /// [`crate::anchor::null_as_nan`]).
    #[serde(with = "crate::anchor::null_as_nan")]
    pub start: f64,
    pub step:  f64,
    /// The emit window's end, baked from the model horizon — NaN while that
    /// horizon is an unresolved anchor (see [`crate::anchor::null_as_nan`]).
    /// The anchor resolver overwrites it with the resolved horizon. The
    /// reactive-trigger evaluator emits up to this value
    /// (`schedule_emit_times` in `sim/src/reactive.rs`), which is why `--to`
    /// may not extend the horizon of a model with reactive policies while a
    /// stream's schedule ends at the old horizon (`cli/src/util.rs`).
    #[serde(with = "crate::anchor::null_as_nan")]
    pub end:   f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationSchedule {
    AtTimes(Vec<f64>),
    Regular(RegularSchedule),
}

// ── Declared file columns ──────────────────────────────────────────────────────

/// The role of a declared file column (the `columns { name : role }` block).
///
/// Serialises to match the OCaml IR: `Time` → the bare string `"time"`;
/// `Dim(d)` → `{"dim": d}`; `Value(k)` → `{"value": "<param_kind>"}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnRole {
    /// The time axis (exactly one per stream) — the fit time source.
    Time,
    /// A model dimension; values bind to that dimension's levels.
    Dim(String),
    /// An observed value of the given DSL type (count/real/probability/…) —
    /// either the `~` LHS (scored) or RHS-referenced auxiliary data.
    Value(ParamKind),
    /// The opening boundary of the period this row covers. Paired
    /// with exactly one [`ColumnRole::WindowStop`], and mutually exclusive
    /// with [`ColumnRole::Time`]: a stream declares exactly one set of
    /// temporal columns, either a time column or a window pair.
    WindowStart,
    /// The closing boundary of the period this row covers. Also the stream's
    /// fit time source, so every consumer of an "observation time" reads the
    /// period's close. That is a position on the time axis only: it
    /// does not assert when the observation was reported, and camdl has no
    /// report-date concept — reporting delay is modelled, never read from a
    /// file's temporal columns.
    WindowStop,
}

/// One declared file column: header name + role.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObsColumn {
    pub name: String,
    pub role: ColumnRole,
}

/// One `(dimension, level)` pair identifying a stratum cell. Named fields
/// (not a tuple) so an illegal half-built selector is unrepresentable, and
/// the JSON shape mirrors `ColumnRole::Dim`'s `{"dim": d}` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StratumKey {
    pub dim:   String,
    pub level: String,
}

/// What each row of an interval stream covers.
///
/// This is the fully expanded form: every surface spelling lowers here, and
/// all calendar arithmetic is done by the expander, so the runtime never needs
/// to know how long a day is in the model's axis units. `offset` and `span`
/// are already in axis units. With `t` the row's own label and `one_day`
/// converted likewise:
///
/// | surface              | lowers to                            | `t = 11 Jul`, `d = 7 days` |
/// | -------------------- | ------------------------------------ | -------------------------- |
/// | `covers = day(t)`    | `From  { offset: 0, span: one_day }` | `[11 Jul, 12 Jul)`         |
/// | `starting_on(t, d)`  | `From  { offset: 0, span: d }`       | `[11 Jul, 18 Jul)`         |
/// | `ending_on(t, d)`    | `Until { offset: one_day, span: d }` | `[5 Jul, 12 Jul)` 11th in  |
/// | `closing_at(t, d)`   | `Until { offset: 0, span: d }`       | `[4 Jul, 11 Jul)` 11th out |
/// | window columns       | `WindowColumns`                      | as written                 |
///
/// Two anchors rather than one because the label pins a different end in each
/// case: `ending_on` and `closing_at` fix the row's close and measure
/// backwards. They are near-synonyms in English and differ by a whole day:
/// "week ending 11 July" includes the 11th, so the close is the 12th;
/// "closing at 11 July" excludes it — the label is the closing boundary, which
/// is pomp's accumulator convention and what camdl's own `simulate --obs`
/// writes.
///
/// A uniform form's span is a constant. A width that varies row to row is
/// expressed as `WindowColumns`, which states both boundaries outright. A
/// duration naming a data column would say the same thing and would need its
/// own convention about whether the labelled day is included, which is the
/// off-by-one this type exists to remove.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Covers {
    /// `start = t + offset`, `stop = start + span`.
    From { offset: f64, span: f64 },
    /// `stop = t + offset`, `start = stop − span`.
    Until { offset: f64, span: f64 },
    /// `start` and `stop` are read per row from the columns carrying the
    /// `window_start` / `window_stop` roles. The only form that can state a
    /// gap between consecutive rows, or a width that varies row to row.
    WindowColumns,
}

impl Covers {
    /// The `[start, stop)` a uniform form assigns to the row labelled `label`,
    /// in axis units — the one arithmetic both the loader (reading a label
    /// column) and the emitter (writing one) perform, so they cannot disagree
    /// about what a label means. `None` for `WindowColumns`, whose boundaries
    /// are data, not arithmetic.
    pub fn period_of(&self, label: f64) -> Option<(f64, f64)> {
        match *self {
            Covers::From { offset, span } => {
                let start = label + offset;
                Some((start, start + span))
            }
            Covers::Until { offset, span } => {
                let stop = label + offset;
                Some((stop - span, stop))
            }
            Covers::WindowColumns => None,
        }
    }
}

// ── Observation model ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationModel {
    pub name:          String,
    /// The `from <label>` data-source key — the thing `--data label=file`
    /// binds a file to (defaults to `name`).
    pub source:        String,
    /// The explicit file schema. The loader binds the data file's columns by
    /// these declared names; the `Time` column is the fit time source.
    pub columns:       Vec<ObsColumn>,
    /// The `~` LHS — the declared value column the likelihood scores.
    pub scored:        String,
    /// The emission cadence for simulation (`emit_schedule`). The fit path reads
    /// the data file's time column and never consults this; `None` for a
    /// fit-only model that omits it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emit_schedule: Option<ObservationSchedule>,
    /// For a stratified observation stream (`cases[p in patch] ~ ...`), the
    /// (dimension, level) pairs identifying which stratum cell this expanded
    /// leaf observes — `[{dim: "patch", level: "p1"}]`. Empty for an
    /// unstratified stream. Populated by the OCaml expander from the stream's
    /// header indices; the long-form loader routes each file row to the leaf
    /// whose `stratum` matches the row's `: dim` column values by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stratum:       Vec<StratumKey>,
    /// What each row covers — the `covers = …` declaration, or
    /// [`Covers::WindowColumns`] when the stream carries a `window_start` /
    /// `window_stop` pair instead. An accumulating projection always carries
    /// `Some`: the compiler requires the declaration (E350) because no default
    /// is right — the same date column means three different spans depending
    /// on the source — and the runtime refuses an IR that lacks it. `None` is
    /// a state read (`prevalence(...)`), which has no window; declaring one
    /// for it is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covers:        Option<Covers>,
    pub projection:    Projection,
    /// ∂projection/∂compartment for a `DerivedExpr` (nonlinear) projection: the
    /// state derivative the ODE observation gradient chains through the
    /// forward sensitivities (`∂proj/∂θ = Σ_j ∂proj/∂x_j · S[j]`). Empty (and
    /// omitted) for a linear projection (`CurrentPop*`/`CumulativeFlow*`, a
    /// selection of state, not a nonlinear function of it) and when the
    /// compile emits no state gradients; populated by the OCaml WrtPop pass,
    /// as `rate_state_grad` is for a rate.
    #[serde(default, skip_serializing_if = "crate::deriv::CompGradMap::is_empty")]
    pub projection_state_grad: crate::deriv::CompGradMap,
    /// ∂projection/∂flow_binding for a `FlowBindings { projected: Some(e) }`
    /// projection: the partial derivative w.r.t. each named accumulated flow
    /// binding, chained with bin-flow sensitivities in ODE gradients.
    #[serde(default, skip_serializing_if = "crate::deriv::FlowGradMap::is_empty")]
    pub projection_flow_grad: crate::deriv::FlowGradMap,
    pub likelihood:    Likelihood,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ConstExpr, Expr};

    #[test]
    fn temporal_kind_classifies_every_projection_variant() {
        use TemporalKind::*;
        // incidence — accumulated over a reporting interval
        assert_eq!(Projection::CumulativeFlow("inc".into()).temporal_kind(), Interval);
        assert_eq!(
            Projection::CumulativeFlowSum(vec!["a".into(), "b".into()]).temporal_kind(),
            Interval
        );
        assert_eq!(
            Projection::FlowRatio {
                numerator: vec!["a".into()],
                denominator: vec!["a".into(), "b".into()],
            }
            .temporal_kind(),
            Interval,
            "a ratio of two accumulated flows is taken over the row's window"
        );
        assert_eq!(
            Projection::FlowBindings {
                bindings: vec![ObsFlowBinding { name: "a".into(), flows: vec!["inf".into()] }],
                projected: None,
            }
            .temporal_kind(),
            Interval,
            "stream-local accumulated flow bindings are interval-valued"
        );
        // prevalence — read at the observation instant
        assert_eq!(Projection::CurrentPop("I".into()).temporal_kind(), Instant);
        assert_eq!(
            Projection::CurrentPopSum(vec!["B1".into(), "B2".into()]).temporal_kind(),
            Instant
        );
        assert_eq!(
            Projection::DerivedExpr(Expr::Const(ConstExpr { value: 0.0 })).temporal_kind(),
            Instant
        );
    }
}
