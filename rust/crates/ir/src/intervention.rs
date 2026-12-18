use serde::{Deserialize, Serialize};
use crate::expr::Expr;

// ── Schedule ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecurringSchedule {
    /// The window start: the schedule's own `from`, or the model's
    /// `simulate { from }` when it declares none — NaN while that start is an
    /// unresolved anchor (see [`crate::anchor::null_as_nan`]).
    #[serde(with = "crate::anchor::null_as_nan")]
    pub start:  f64,
    pub period: f64,
    /// The window end. Compiler-baked from the model horizon when the schedule
    /// declares no `to`, so it is NaN while that horizon is an unresolved
    /// anchor — see [`crate::anchor::null_as_nan`].
    #[serde(with = "crate::anchor::null_as_nan")]
    pub end:    f64,
    /// Day within each period when the event fires. Fire times are
    /// `at_day + k * period` for the smallest k where target >= start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_day: Option<f64>,
}

/// One entry of an [`InterventionSchedule::AtUnbound`] schedule before
/// `bind` expands external list tables and folds external scalar lookups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScheduleEntry {
    /// A single fire-time expression (which may reference an external scalar
    /// table, a constant, or a parameter).
    Time(Expr),
    /// Every instant of one cell of a list table (`summer_start`, `campaigns[p]`).
    List { table: String, cell: usize },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterventionSchedule {
    AtTimes(Vec<f64>),
    /// A parametric `at [...]` list. Each `Expr` is evaluated once per
    /// simulation start against the current `params` vector to yield a
    /// concrete fire time. The OCaml expander emits this variant only when
    /// at least one entry references a parameter (or another non-constant
    /// expression); a fully constant list is `AtTimes`.
    AtTimesExpr(Vec<Expr>),
    /// An `at` list with an entry reading an external table (list or scalar).
    /// `bind` replaces this with `AtTimes` (if every entry resolves to a
    /// constant) or `AtTimesExpr`; `CompiledModel::new` refuses one that
    /// reaches it.
    AtUnbound(Vec<ScheduleEntry>),
    Recurring(RecurringSchedule),
}

// ── Actions ───────────────────────────────────────────────────────────────────
//
// The smooth-jump actions carry `∂amount/∂θ` (`*_grad`, a `ParamGradMap`):
// the source term of the event-jump sensitivity `S⁺ = ∂Φ/∂x·S⁻ + ∂Φ/∂θ` that
// the ODE gradient path applies when the effect fires. It is the action's
// counterpart of `rate_grad`: emitted by the compiler's `differentiate_action`,
// keyed by parameter name, an absent key a derivative of zero, and a
// coefficient whose derivative is not emitted a serialized
// `DerivEntry::Unsupported` that the gradient gate refuses. Omitted on the wire
// when empty (a constant amount). `AbsoluteTransfer` carries none: its jump
// `min(count, source)` is nonsmooth, so the gate refuses it rather than
// differentiate it. A `GroupedTransfer` follows the same split: its fraction
// form carries `fraction_grad`, its count form nothing. The model hash leaves
// these maps out, as it does every compiler-derived gradient map.

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FractionTransfer {
    pub src:      String,
    /// Destination compartment, or `None` when the declared destination is a
    /// verified derived compartment (draining `src` without a destination slot).
    pub dst:      Option<String>,
    pub fraction: Expr,
    /// `∂fraction/∂θ` (see the module note above).
    #[serde(default, skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub fraction_grad: crate::deriv::ParamGradMap,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbsoluteTransfer {
    pub src:   String,
    /// Destination compartment, or `None` for a verified derived destination.
    pub dst:   Option<String>,
    pub count: Expr,
}

/// How much a [`GroupedTransfer`] moves out of its source cells together.
#[derive(Debug, Clone, PartialEq)]
pub enum GroupedAmount {
    /// `fraction = f`: the share `f` of the cells' total. `fraction_grad` is
    /// `∂fraction/∂θ`, as on [`FractionTransfer`].
    Fraction { fraction: Expr, fraction_grad: crate::deriv::ParamGradMap },
    /// `count = n`: `n` individuals, or the cells' total if that is smaller.
    /// Nonsmooth, so it carries no gradient, like [`AbsoluteTransfer`].
    Count { count: Expr },
}

/// A transfer out of the stages of one cell of a staged compartment, which
/// are one population: `transfer(fraction = f, from = E[pre], to = R[pre])`
/// where `E` has an Erlang dwell. `pairs` lists, in stage order, each source
/// stage cell with the cell its individuals go to.
///
/// The amount is evaluated once per firing and applies to the sum of the
/// source cells. On integer compartments that total is rounded once and then
/// divided among the stages in proportion to their occupancy, so the number
/// moved does not depend on the number of stages; `sim::effects` holds the
/// rules.
///
/// On the wire: `{"pairs": [["E_s1","R"], ...], "fraction": ..}` (with
/// `fraction_grad` when it is not empty) or `{"pairs": .., "count": ..}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "GroupedTransferWire", into = "GroupedTransferWire")]
pub struct GroupedTransfer {
    pub pairs:  Vec<(String, Option<String>)>,
    pub amount: GroupedAmount,
}

impl GroupedTransfer {
    /// The source cells, in stage order.
    pub fn sources(&self) -> impl Iterator<Item = &str> {
        self.pairs.iter().map(|(s, _)| s.as_str())
    }

    /// The amount expression: the fraction or the count.
    pub fn amount_expr(&self) -> &Expr {
        match &self.amount {
            GroupedAmount::Fraction { fraction, .. } => fraction,
            GroupedAmount::Count { count } => count,
        }
    }
}

/// The JSON object of a [`GroupedTransfer`]: the amount's fields beside
/// `pairs`, exactly one of `fraction` and `count` present.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GroupedTransferWire {
    pairs: Vec<(String, Option<String>)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fraction: Option<Expr>,
    #[serde(default, skip_serializing_if = "std::collections::HashMap::is_empty")]
    fraction_grad: crate::deriv::ParamGradMap,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    count: Option<Expr>,
}

impl TryFrom<GroupedTransferWire> for GroupedTransfer {
    type Error = String;
    fn try_from(w: GroupedTransferWire) -> Result<Self, String> {
        let amount = match (w.fraction, w.count) {
            (Some(fraction), None) => {
                GroupedAmount::Fraction { fraction, fraction_grad: w.fraction_grad }
            }
            (None, Some(count)) if w.fraction_grad.is_empty() => GroupedAmount::Count { count },
            (None, Some(_)) => {
                return Err("grouped_transfer: `fraction_grad` beside `count`".into());
            }
            (Some(_), Some(_)) | (None, None) => {
                return Err(
                    "grouped_transfer must have exactly one of `fraction` and `count`".into(),
                );
            }
        };
        Ok(GroupedTransfer { pairs: w.pairs, amount })
    }
}

impl From<GroupedTransfer> for GroupedTransferWire {
    fn from(g: GroupedTransfer) -> Self {
        let (fraction, fraction_grad, count) = match g.amount {
            GroupedAmount::Fraction { fraction, fraction_grad } => {
                (Some(fraction), fraction_grad, None)
            }
            GroupedAmount::Count { count } => (None, Default::default(), Some(count)),
        };
        GroupedTransferWire { pairs: g.pairs, fraction, fraction_grad, count }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetAction {
    pub compartment: String,
    pub value:       Expr,
    /// `∂value/∂θ` (see the module note above).
    #[serde(default, skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub value_grad:  crate::deriv::ParamGradMap,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddAction {
    pub compartment: String,
    pub count:       Expr,
    /// `∂count/∂θ` (see the module note above).
    #[serde(default, skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub count_grad:  crate::deriv::ParamGradMap,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    FractionTransfer(FractionTransfer),
    AbsoluteTransfer(AbsoluteTransfer),
    GroupedTransfer(GroupedTransfer),
    Set(SetAction),
    Add(AddAction),
}

// ── Reactive trigger predicate ───────────────────────────────────────────────

/// A comparison operator in a reactive trigger predicate. A separate type
/// from the rate-expression `BinOp` comparisons: a trigger is
/// a different language with different leaves, so its operators do not belong in
/// the shared `Expr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Neq,
}

/// How a windowed observation stream is reduced to a single trigger value.
/// `observed(s)` is `Latest`; `sum_observed(s, window=..)` is `Sum`. `Mean`
/// and `Max` have no DSL spelling: the IR and the runtime carry them, and the
/// compiler does not emit them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObsReducer {
    /// The most recent observed value of the stream (`observed(s)`).
    Latest,
    /// Sum over the trailing window (`sum_observed(s, window=..)`).
    Sum,
    /// Mean over the trailing window.
    Mean,
    /// Maximum over the trailing window.
    Max,
}

/// The observed quantity a trigger comparison reads: surveillance history a
/// policy can see, not latent model state. It is outside the shared rate
/// `Expr`, so `observed(...)` is not expressible in a transition rate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerQuantity {
    /// `observed(stream)` / `sum_observed(stream, window=..)`: the observation
    /// data stream visible to policy, reduced over an optional trailing window.
    Observed {
        /// The observation stream name (expanded, e.g. `weekly_afp_borno`).
        stream: String,
        /// Trailing window length in model time units; `None` ⇒ the current
        /// observation only (point value).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window: Option<f64>,
        reducer: ObsReducer,
    },
}

/// The right-hand side a trigger comparison tests against: a static scalar,
/// a literal or a parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerThreshold {
    /// A numeric literal threshold.
    Const(f64),
    /// A model parameter used as the threshold.
    Param(String),
}

/// A reactive trigger predicate: a boolean over observed-quantity
/// comparisons. Its own type, not the shared `Expr`, so it is boolean-valued
/// by construction (a non-boolean `when` is not representable), and its
/// `observed(...)` leaves are not expressible in rate expressions. Evaluated by the forward chain-binomial backend's reactive
/// agenda (`sim::reactive::ReactiveAgenda`); every other backend, and every
/// inference method, rejects a reactive model at dispatch by the capability
/// check (`REACTIVE_INTERVENTIONS`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerExpr {
    /// A single comparison `quantity <op> threshold`.
    Cmp {
        lhs: TriggerQuantity,
        op: CmpOp,
        rhs: TriggerThreshold,
    },
    /// Both sub-predicates must hold.
    And(Box<TriggerExpr>, Box<TriggerExpr>),
    /// Either sub-predicate holds.
    Or(Box<TriggerExpr>, Box<TriggerExpr>),
    /// Negation.
    Not(Box<TriggerExpr>),
}

// ── Fire source ─────────────────────────────────────────────────────────────

/// A reactive (state/observation-triggered) fire source: fire when
/// `when_` holds, `after` a non-negative lag, optionally rate-limited by
/// `cooldown`. The action grammar and effect resolution are shared with
/// scheduled interventions — only the fire source differs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactiveTrigger {
    /// The trigger predicate — a [`TriggerExpr`] over `observed(stream)` /
    /// `sum_observed(stream, window=..)` comparisons. `when` is a Rust keyword,
    /// so the field is `when_`; the wire key stays `when`.
    #[serde(rename = "when")]
    pub when_: TriggerExpr,
    /// Non-negative lag (model time units) between the trigger firing and the
    /// effect being applied. Default `0`.
    pub after: f64,
    /// Fire-and-disable: `true` ⇒ the policy fires at most once. Mutually
    /// exclusive with `cooldown` (rejected by the compiler).
    pub once: bool,
    /// Minimum time between firings when `once = false`. Absent ⇒ no rate limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown: Option<f64>,
}

/// How an intervention's fire times are produced. Orthogonal to
/// [`InterventionKind`] (the toggling/structural axis): a reactive policy is
/// `kind = Scenario, fire = Reactive(..)`. Splitting the fire source from the
/// kind makes one illegal pairing unrepresentable: a reactive policy cannot
/// also carry a scheduled time list. The kind and the fire source are
/// independent fields of [`Intervention`], so `kind = Event, fire =
/// Reactive(..)` can be constructed; the compiler never emits it (a
/// `reactive_interventions {}` policy lowers to `kind = Scenario`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FireSource {
    /// Fixed schedule: `at [...]`, recurring, or parametric `at`. Used by both
    /// `Scenario` and `Event` interventions.
    Scheduled(InterventionSchedule),
    /// State/observation-triggered policy. Fire times are discovered at runtime
    /// by the reactive agenda, which the forward chain-binomial backend runs;
    /// every other backend rejects a reactive model at dispatch.
    Reactive(ReactiveTrigger),
}

impl FireSource {
    /// The static schedule, if this is a scheduled fire source. `Reactive`
    /// sources have no static schedule (their fire times are discovered at
    /// runtime), so the static fire-time machinery skips them; the reactive
    /// agenda discovers them as the run proceeds.
    pub fn schedule(&self) -> Option<&InterventionSchedule> {
        match self {
            FireSource::Scheduled(s) => Some(s),
            FireSource::Reactive(_) => None,
        }
    }

    /// True for a `Reactive` fire source. Used by `required_capabilities` to
    /// raise the `REACTIVE_INTERVENTIONS` flag.
    pub fn is_reactive(&self) -> bool {
        matches!(self, FireSource::Reactive(_))
    }
}

// ── Intervention ──────────────────────────────────────────────────────────────

/// Distinguishes the two DSL constructs that both lower to [`Intervention`].
/// This is the *toggling* (structural) axis; how fire times are *produced* is
/// the orthogonal [`FireSource`] axis, so a reactive policy is
/// `kind = Scenario, fire = Reactive(..)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterventionKind {
    /// `interventions {}` — toggled by enable/disable/set/scale scenarios.
    #[default]
    Scenario,
    /// `events {}` — fires at its schedule unconditionally: no scenario
    /// enables or disables it.
    Event,
}

impl InterventionKind {
    /// True for `Scenario` — the serialisation default, skipped on the wire,
    /// so a scenario intervention carries no `kind` key.
    pub fn is_scenario(&self) -> bool {
        matches!(self, Self::Scenario)
    }
    /// True for `Event` — fires unconditionally, not scenario-toggled.
    pub fn is_event(&self) -> bool {
        matches!(self, Self::Event)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Intervention {
    pub name:     String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_name: Option<String>,
    /// How fire times are produced — a fixed schedule
    /// ([`FireSource::Scheduled`]) or a reactive trigger
    /// ([`FireSource::Reactive`]).
    pub fire: FireSource,
    pub actions:  Vec<Action>,
    /// Which DSL construct declared this — `Event` (fires unconditionally,
    /// from `events {}`) or `Scenario` (scenario-toggled, from
    /// `interventions {}`). Absent on the wire ⇒ `Scenario` (the default).
    #[serde(default, skip_serializing_if = "InterventionKind::is_scenario")]
    pub kind: InterventionKind,
    /// External table input names that contributed to this schedule (e.g.
    /// `["calendar"]`). Populated at compile time for `AtUnbound` schedules
    /// and preserved when `bind` lowers them to `AtTimes`/`AtTimesExpr`.
    /// Provenance metadata only (excluded from the model hash), omitted on
    /// the wire when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub schedule_sources: Vec<String>,
}

#[cfg(test)]
mod reactive_serde_tests {
    use super::*;

    /// Pins the OCaml→Rust wire contract for a reactive intervention:
    /// the exact JSON `camdlc` emits must deserialize to the expected structure,
    /// and round-trip. A drift in either serde impl trips this.
    #[test]
    fn reactive_intervention_round_trips_camdlc_wire_shape() {
        let json = r#"{"name":"sia","fire":{"reactive":{"after":21.0,"cooldown":180.0,"once":false,"when":{"cmp":{"lhs":{"observed":{"reducer":"sum","stream":"weekly_afp","window":28.0}},"op":"ge","rhs":{"param":"afp_trigger_threshold"}}}}},"actions":[{"fraction_transfer":{"src":"S","dst":"V","fraction":{"param":"sia_coverage"}}}]}"#;
        let iv: Intervention =
            serde_json::from_str(json).expect("deserialize reactive intervention");
        assert_eq!(iv.name, "sia");
        // No `kind` key on the wire ⇒ Scenario (a reactive policy is toggleable).
        assert_eq!(iv.kind, InterventionKind::Scenario);
        let trig = match &iv.fire {
            FireSource::Reactive(t) => t,
            FireSource::Scheduled(_) => panic!("expected a reactive fire source"),
        };
        assert_eq!(trig.after, 21.0);
        assert!(!trig.once);
        assert_eq!(trig.cooldown, Some(180.0));
        match &trig.when_ {
            TriggerExpr::Cmp {
                lhs: TriggerQuantity::Observed { stream, window, reducer },
                op,
                rhs,
            } => {
                assert_eq!(stream, "weekly_afp");
                assert_eq!(*window, Some(28.0));
                assert_eq!(*reducer, ObsReducer::Sum);
                assert_eq!(*op, CmpOp::Ge);
                assert_eq!(*rhs, TriggerThreshold::Param("afp_trigger_threshold".into()));
            }
            _ => panic!("expected a single observed >= param comparison"),
        }
        let reser = serde_json::to_string(&iv).expect("re-serialize");
        let iv2: Intervention = serde_json::from_str(&reser).expect("re-deserialize");
        assert_eq!(iv, iv2, "reactive intervention must round-trip");
    }

    /// Pins the OCaml→Rust wire contract for an action's `∂amount/∂θ`: the
    /// keys `camdlc` emits (`count_grad`, `value_grad`,
    /// `fraction_grad`) must land in the fields the ODE gradient path reads. A
    /// key mismatch between the two serde implementations would not fail
    /// deserialization — `#[serde(default)]` would silently leave the map
    /// empty, and the event jump would carry a zero source term.
    #[test]
    fn action_amount_grad_round_trips_camdlc_wire_shape() {
        use crate::deriv::DerivEntry;
        let json = r#"{"name":"importation","fire":{"scheduled":{"at_times":[200.0]}},"actions":[{"add":{"compartment":"I","count":{"param":"seed"},"count_grad":{"seed":{"grad":{"const":1.0}}}}},{"set":{"compartment":"V","value":{"param":"v0"},"value_grad":{"v0":{"grad":{"const":1.0}}}}},{"fraction_transfer":{"src":"S","dst":"V","fraction":{"param":"cov"},"fraction_grad":{"cov":{"grad":{"const":1.0}}}}},{"absolute_transfer":{"src":"S","dst":"V","count":{"const":5.0}}}],"kind":"event"}"#;
        let iv: Intervention = serde_json::from_str(json).expect("deserialize");
        let one = DerivEntry::Grad(Expr::const_(1.0));
        match &iv.actions[0] {
            Action::Add(a) => assert_eq!(a.count_grad.get("seed"), Some(&one)),
            other => panic!("expected add, got {other:?}"),
        }
        match &iv.actions[1] {
            Action::Set(s) => assert_eq!(s.value_grad.get("v0"), Some(&one)),
            other => panic!("expected set, got {other:?}"),
        }
        match &iv.actions[2] {
            Action::FractionTransfer(ft) => assert_eq!(ft.fraction_grad.get("cov"), Some(&one)),
            other => panic!("expected fraction_transfer, got {other:?}"),
        }
        let reser = serde_json::to_string(&iv).expect("re-serialize");
        assert!(reser.contains("\"count_grad\"") && reser.contains("\"value_grad\"")
            && reser.contains("\"fraction_grad\""), "{reser}");
        let iv2: Intervention = serde_json::from_str(&reser).expect("re-deserialize");
        assert_eq!(iv, iv2, "action gradients must round-trip");

        // An empty map is omitted on the wire (a constant amount writes none).
        let plain = Action::Add(AddAction {
            compartment: "I".into(),
            count: Expr::const_(5.0),
            count_grad: Default::default(),
        });
        let s = serde_json::to_string(&plain).unwrap();
        assert!(!s.contains("count_grad"), "an empty amount gradient must be omitted: {s}");
    }

    /// Pins the wire shape of a grouped transfer as `camdlc` writes it: the
    /// amount's fields sit beside `pairs`, `fraction` (with `fraction_grad`
    /// when it is not empty) or `count`.
    #[test]
    fn grouped_transfer_round_trips_camdlc_wire_shape() {
        use crate::deriv::DerivEntry;
        let fraction = r#"{"grouped_transfer":{"pairs":[["E_pre_s1","E_sch_s1"],["E_pre_s2","E_sch_s2"]],"fraction":{"param":"cov"},"fraction_grad":{"cov":{"grad":{"const":1.0}}}}}"#;
        let a: Action = serde_json::from_str(fraction).expect("deserialize the fraction form");
        match &a {
            Action::GroupedTransfer(GroupedTransfer {
                pairs,
                amount: GroupedAmount::Fraction { fraction, fraction_grad },
            }) => {
                assert_eq!(pairs, &vec![
                    ("E_pre_s1".to_string(), Some("E_sch_s1".to_string())),
                    ("E_pre_s2".to_string(), Some("E_sch_s2".to_string())),
                ]);
                assert_eq!(fraction, &Expr::param("cov"));
                assert_eq!(fraction_grad.get("cov"), Some(&DerivEntry::Grad(Expr::const_(1.0))));
            }
            other => panic!("expected a grouped fraction transfer, got {other:?}"),
        }
        assert_eq!(serde_json::to_string(&a).unwrap(), fraction, "the fraction form re-serializes as written");

        let count = r#"{"grouped_transfer":{"pairs":[["E_s1","R"],["E_s2","R"]],"count":{"const":5.0}}}"#;
        let a: Action = serde_json::from_str(count).expect("deserialize the count form");
        assert!(matches!(&a, Action::GroupedTransfer(GroupedTransfer {
            amount: GroupedAmount::Count { count }, ..
        }) if count == &Expr::const_(5.0)));
        assert_eq!(serde_json::to_string(&a).unwrap(), count, "the count form re-serializes as written");

        // A constant fraction has no gradient, and none is written.
        let plain = Action::GroupedTransfer(GroupedTransfer {
            pairs: vec![("E_s1".into(), Some("R".into())), ("E_s2".into(), Some("R".into()))],
            amount: GroupedAmount::Fraction {
                fraction: Expr::const_(0.5),
                fraction_grad: Default::default(),
            },
        });
        assert!(!serde_json::to_string(&plain).unwrap().contains("fraction_grad"));
    }

    /// A grouped transfer has exactly one amount; anything else is refused at
    /// the boundary and never read as one form or the other.
    #[test]
    fn grouped_transfer_with_no_single_amount_is_refused() {
        let pairs = r#""pairs":[["E_s1","R"],["E_s2","R"]]"#;
        for (what, body) in [
            ("both amounts", format!(r#"{{{pairs},"fraction":{{"const":0.5}},"count":{{"const":5.0}}}}"#)),
            ("no amount", format!("{{{pairs}}}")),
            ("a gradient beside a count", format!(r#"{{{pairs},"count":{{"const":5.0}},"fraction_grad":{{"p":{{"grad":{{"const":1.0}}}}}}}}"#)),
            ("an unknown field", format!(r#"{{{pairs},"fraction":{{"const":0.5}},"src":"E_s1"}}"#)),
            ("a pair of three cells", r#"{"pairs":[["E_s1","R","Q"],["E_s2","R"]],"fraction":{"const":0.5}}"#.to_string()),
        ] {
            let json = format!(r#"{{"grouped_transfer":{body}}}"#);
            assert!(serde_json::from_str::<Action>(&json).is_err(), "{what} must be refused: {json}");
        }
    }

    /// The compound predicate variants (and/or/not) and the other reducers /
    /// threshold cases round-trip.
    #[test]
    fn compound_trigger_round_trips() {
        let trig = ReactiveTrigger {
            when_: TriggerExpr::And(
                Box::new(TriggerExpr::Cmp {
                    lhs: TriggerQuantity::Observed {
                        stream: "a".into(),
                        window: None,
                        reducer: ObsReducer::Latest,
                    },
                    op: CmpOp::Gt,
                    rhs: TriggerThreshold::Const(1.0),
                }),
                Box::new(TriggerExpr::Not(Box::new(TriggerExpr::Cmp {
                    lhs: TriggerQuantity::Observed {
                        stream: "b".into(),
                        window: Some(7.0),
                        reducer: ObsReducer::Mean,
                    },
                    op: CmpOp::Le,
                    rhs: TriggerThreshold::Param("k".into()),
                }))),
            ),
            after: 0.0,
            once: true,
            cooldown: None,
        };
        let fs = FireSource::Reactive(trig);
        let json = serde_json::to_string(&fs).expect("serialize");
        let fs2: FireSource = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(fs, fs2, "compound reactive fire source must round-trip");
    }
}
