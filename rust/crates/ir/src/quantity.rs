//! Generated quantities: named reductions of what a simulation produces, of
//! latent state or of a simulated observation stream. A quantity is reported
//! like an observation but has no likelihood and is never scored. It is
//! reporting only: the model hash skips it, so adding or editing a quantity
//! does not change the model's identity.
//!
//! These are the IR definition types. The runtime evaluator and its censoring
//! and banding types are in `sim::quantity`.
//!
//! A quantity's state expression is a plain [`Expr`], restricted to a subset:
//! `check_quantity_legal` in `ir::validate` refuses the leaves that have no
//! meaning over a finished trajectory, following `BindingRef`s into their
//! bodies. The restriction is checked by validation, not by a constructor,
//! because a newtype over `Expr` would deserialize transparently and bypass any
//! smart constructor, and the OCaml IR has no private-constructor newtype.

use serde::{Deserialize, Serialize};
use crate::expr::{BinOp, Expr, UnOp};
use crate::observation::StratumKey;

// ── Quantity ───────────────────────────────────────────────────────────────────

/// A named reduction of a simulation output to a reported summary, with no
/// likelihood. Stratified quantities are fully expanded, one leaf per cell
/// tagged with `stratum`, as an `ObservationModel` is; the IR has no
/// index-binding field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Quantity {
    pub name: String,
    /// The `(dimension, level)` cell this expanded leaf reports; empty for a
    /// whole-population quantity. Mirrors `ObservationModel::stratum`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stratum: Vec<StratumKey>,
    pub body: QuantityBody,
    /// The resolved dimension of the reduced value, as `(P exponent, T
    /// exponent)`. Computed by the OCaml `dimcheck` pass and stored so the
    /// contrast reducer can check that its operands agree in dimension
    /// without re-deriving it. `None`, and omitted on the wire, when the
    /// dimension is undetermined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimension: Option<(i32, i32)>,
}

/// Either a reduction of a source series, or reduction arithmetic over earlier
/// scalar quantities. Externally tagged (`{"reduced": …}` / `{"derived": …}`) so
/// the wire shape is stable as variants are added.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantityBody {
    /// A series, optionally reduced over time. `reduce = None` ⇒ a series (one
    /// value per output time); `Some` ⇒ a scalar.
    Reduced {
        source: QuantitySource,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reduce: Option<TemporalReduce>,
    },
    /// Reduction arithmetic: a scalar built from already-defined scalar
    /// quantities (and consts/params). Always a scalar.
    Derived(ScalarExpr),
}

/// What a `Reduced` quantity folds over. Externally tagged (`{"state": <expr>}`,
/// `{"observation": {"stream": …}}`), so adding a variant leaves the encoding
/// of the existing ones unchanged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantitySource {
    /// Latent truth: a quantity-validated `Expr` evaluated against each
    /// trajectory snapshot. `I`, `I / N`, `if I > thresh then 1 else 0`.
    State(Expr),
    /// The simulated observation series of a declared stream (`observations.afp`):
    /// the measurement draw the run already produced (`y_sim`), reduced like
    /// any other series. The reduction folds over the stream's values at its
    /// observation times; the stream must be declared (`E289` otherwise) and
    /// materialized by the run (a runtime check in each command's
    /// materialization path).
    Observation { stream: String },
}

// ── Temporal reductions ─────────────────────────────────────────────────────────

/// A reduction over *time*, with the result *kind* in the type so the output
/// dimension is not a function of the runtime variant. `Value` preserves the
/// series dimension; `Time` yields a time (dimension `T`); `Integral` yields
/// `dim(series)·T`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalReduce {
    Value(ValueReduce),
    Time(TimeReduce),
    /// The trapezoidal area under the series (person-time).
    Integral,
}

/// A reduction whose result has the same dimension as the series. There is no
/// sum: summing a stock over snapshots depends on the output cadence, and a
/// sum is meaningful only for a per-interval flow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueReduce {
    /// The last value — the right reducer for an absorbing stock (`final(D)`).
    Final,
    Max,
    Min,
    Mean,
    /// Number of output times at which the series exceeds the threshold.
    CountAbove(Expr),
    /// Number of output times at which the series is below the threshold.
    CountBelow(Expr),
    /// The series value at the last output time `<=` the anchor (last
    /// observation carried forward); censored outside the trajectory window,
    /// not clamped to it.
    ValueAt(TimeAnchor),
}

/// When a `value_at` reads its series. A separate type, not a bare [`Expr`], so
/// that the observation anchor allowed here is not an expression that could be
/// placed in the model dynamics (as `TriggerQuantity` does for triggers).
///
/// Wire: `{"time": <expr>}` for the constant arm; for the anchor arm, the
/// shared [`crate::anchor::AnchoredTime`] encoding: the bare string
/// `"last_obs"` at zero offset, `{"anchor": …, "offset": …}` with one. Matches
/// the OCaml emitter (`serde.ml`, `value_reduce_to_json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "TimeAnchorWire", into = "TimeAnchorWire")]
pub enum TimeAnchor {
    /// A constant time expression — `date(...)` folded against the origin, or
    /// a model-time literal.
    Time(Expr),
    /// An observation anchor ± a constant offset folded by the compiler. The
    /// caller resolves the anchor's value at evaluation time, so the compiled
    /// model does not depend on data; a context with no data refuses the
    /// quantity rather than reporting it as censored.
    Obs(crate::anchor::AnchoredTime),
}

/// The two wire shapes, as an untagged pair. `Time` requires a `time` key, so a
/// bare anchor string and an `{"anchor": …}` object can only match `Obs` —
/// the discrimination is by shape, with no tag to keep in sync.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum TimeAnchorWire {
    Time { time: Expr },
    Obs(crate::anchor::AnchoredTime),
}

impl From<TimeAnchorWire> for TimeAnchor {
    fn from(w: TimeAnchorWire) -> Self {
        match w {
            TimeAnchorWire::Time { time } => TimeAnchor::Time(time),
            TimeAnchorWire::Obs(a) => TimeAnchor::Obs(a),
        }
    }
}

impl From<TimeAnchor> for TimeAnchorWire {
    fn from(a: TimeAnchor) -> Self {
        match a {
            TimeAnchor::Time(time) => TimeAnchorWire::Time { time },
            TimeAnchor::Obs(a) => TimeAnchorWire::Obs(a),
        }
    }
}

/// A reduction whose result is a *time* (dimension `T`). A non-firing crossing is
/// right-censored at runtime — that is a property of the per-draw value, not of
/// this type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeReduce {
    /// `time_of_max` — the first time the series attains its maximum.
    TimeOfMax,
    /// `time_of_min` — the first time the series attains its minimum.
    TimeOfMin,
    /// `first_above(series, thresh)` — first time the series exceeds the threshold.
    FirstAbove(Expr),
    /// `first_below(series, thresh)` — first time the series falls below it.
    FirstBelow(Expr),
    /// `last_above(series, thresh)` — last time the series exceeds the threshold.
    LastAbove(Expr),
    /// `last_below(series, thresh)` — last time the series falls below it.
    LastBelow(Expr),
}

// ── Reduction arithmetic ────────────────────────────────────────────────────────

/// A reference to an earlier *scalar* quantity, carrying the stratum it resolves
/// in so a cross-stratum mismatch is unconstructible at resolution rather than
/// runtime-checked. The expander fills it per cell, as it expands stratified
/// observations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QRef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stratum: Vec<StratumKey>,
}

/// Reduction arithmetic: a closed, total, scalar-valued expression. A separate
/// type from the rate `Expr` (as `TriggerExpr` is), so a reduced scalar is not
/// expressible in a propensity and a rate leaf is not expressible here.
/// Externally tagged single-key objects, so the derived serde suffices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarExpr {
    Const(f64),
    Param(String),
    /// A previously-defined scalar quantity (topologically ordered).
    QRef(QRef),
    UnOp {
        op: UnOp,
        arg: Box<ScalarExpr>,
    },
    BinOp {
        op: BinOp,
        left: Box<ScalarExpr>,
        right: Box<ScalarExpr>,
    },
    Cond {
        pred: Box<ScalarExpr>,
        then: Box<ScalarExpr>,
        #[serde(rename = "else")]
        else_: Box<ScalarExpr>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Expr;

    fn rt_quantity(q: &Quantity) {
        let json = serde_json::to_string(q).expect("serialize");
        let back: Quantity = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(*q, back, "quantity round-trip changed value; json was {json}");
    }

    #[test]
    fn round_trips_value_at_both_anchors_and_pins_ocaml_wire_shape() {
        // `value_at(I, 20)` — constant anchor.
        let at_const = Quantity {
            name: "size_at_20".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::pop("I")),
                reduce: Some(TemporalReduce::Value(ValueReduce::ValueAt(
                    TimeAnchor::Time(Expr::const_(20.0)),
                ))),
            },
        };
        rt_quantity(&at_const);
        // `value_at(I, last_obs)` — symbolic anchor.
        let at_last = Quantity {
            name: "outbreak_size".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::pop("I")),
                reduce: Some(TemporalReduce::Value(ValueReduce::ValueAt(TimeAnchor::Obs(
                    crate::anchor::AnchoredTime::bare(crate::anchor::ObsAnchor::Last),
                )))),
            },
        };
        rt_quantity(&at_last);
        // `value_at(I, first_obs - 1 'weeks)` — anchor plus a
        // compile-folded offset.
        let at_offset = Quantity {
            name: "before_start".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::pop("I")),
                reduce: Some(TemporalReduce::Value(ValueReduce::ValueAt(TimeAnchor::Obs(
                    crate::anchor::AnchoredTime {
                        anchor: crate::anchor::ObsAnchor::First,
                        offset: -7.0,
                    },
                )))),
            },
        };
        rt_quantity(&at_offset);

        // Pin the wire shapes the OCaml emitter writes (serde.ml,
        // value_reduce_to_json) — a derive-level change that re-tags either
        // form must fail here, not at the next cross-language run.
        let json = serde_json::to_string(&at_const).unwrap();
        assert!(
            json.contains(r#""value_at":{"time":"#),
            "constant anchor must serialize as {{\"time\": <expr>}}: {json}"
        );
        let json = serde_json::to_string(&at_last).unwrap();
        assert!(
            json.contains(r#""value_at":"last_obs""#),
            "a zero-offset anchor must serialize as the bare string: {json}"
        );
        let json = serde_json::to_string(&at_offset).unwrap();
        assert!(
            json.contains(r#""value_at":{"anchor":"first_obs","offset":-7.0}"#),
            "an offset anchor must serialize as the object form: {json}"
        );
    }

    /// The untagged wire pair discriminates by shape, so the constant arm and
    /// the anchor arms must not be able to swallow each other. Decode each of
    /// the three spellings the OCaml side emits and check it lands in the right
    /// variant — `{"time": …}` in particular must not read as an anchor.
    #[test]
    fn time_anchor_wire_forms_discriminate() {
        use crate::anchor::{AnchoredTime, ObsAnchor};
        let cases: [(&str, TimeAnchor); 3] = [
            (r#"{"time":{"const":20.0}}"#, TimeAnchor::Time(Expr::const_(20.0))),
            (r#""last_obs""#, TimeAnchor::Obs(AnchoredTime::bare(ObsAnchor::Last))),
            (
                r#"{"anchor":"last_obs","offset":28.0}"#,
                TimeAnchor::Obs(AnchoredTime { anchor: ObsAnchor::Last, offset: 28.0 }),
            ),
        ];
        for (json, want) in cases {
            let got: TimeAnchor = serde_json::from_str(json).unwrap_or_else(|e| {
                panic!("decode {json}: {e}")
            });
            assert_eq!(got, want, "decode {json}");
        }
    }

    #[test]
    fn round_trips_state_series_and_scalar() {
        // A series state quantity: `prevalence = I / N`, no reduction.
        let series = Quantity {
            name: "prevalence".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::bin_op(
                    BinOp::Div,
                    Expr::pop("I"),
                    Expr::pop("N"),
                )),
                reduce: None,
            },
        };
        // A value-reduction scalar: `peak = max(I / N)`.
        let peak = Quantity {
            name: "peak_prevalence".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::bin_op(
                    BinOp::Div,
                    Expr::pop("I"),
                    Expr::pop("N"),
                )),
                reduce: Some(TemporalReduce::Value(ValueReduce::Max)),
            },
        };
        // A time reduction with an Expr threshold: `first_above(I, i_thresh)`.
        let onset = Quantity {
            name: "takeoff_time".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::pop("I_total")),
                reduce: Some(TemporalReduce::Time(TimeReduce::FirstAbove(Expr::param(
                    "i_thresh",
                )))),
            },
        };
        // An integral: `person_days = integral(I)`.
        let pd = Quantity {
            name: "person_days_inf".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::pop("I")),
                reduce: Some(TemporalReduce::Integral),
            },
        };
        // A stratified count reduction.
        let pos = Quantity {
            name: "positive_months".into(),
            stratum: vec![StratumKey { dim: "patch".into(), level: "p1".into() }],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::pop("I_p1")),
                reduce: Some(TemporalReduce::Value(ValueReduce::CountAbove(Expr::param(
                    "i_thresh",
                )))),
            },
        };
        for q in [&series, &peak, &onset, &pd, &pos] {
            rt_quantity(q);
        }
    }

    #[test]
    fn round_trips_reduction_arithmetic() {
        // `outbreak_dur = fadeout_time - takeoff_time`, with an abs and a cond to
        // exercise UnOp/BinOp/Cond/QRef.
        let dur = Quantity {
            name: "outbreak_dur".into(),
            stratum: vec![StratumKey { dim: "patch".into(), level: "p1".into() }],
            dimension: None,
            body: QuantityBody::Derived(ScalarExpr::UnOp {
                op: UnOp::Abs,
                arg: Box::new(ScalarExpr::BinOp {
                    op: BinOp::Sub,
                    left: Box::new(ScalarExpr::QRef(QRef {
                        name: "fadeout_time".into(),
                        stratum: vec![StratumKey { dim: "patch".into(), level: "p1".into() }],
                    })),
                    right: Box::new(ScalarExpr::Cond {
                        pred: Box::new(ScalarExpr::Const(1.0)),
                        then: Box::new(ScalarExpr::QRef(QRef {
                            name: "takeoff_time".into(),
                            stratum: vec![],
                        })),
                        else_: Box::new(ScalarExpr::Param("t0".into())),
                    }),
                }),
            }),
        };
        rt_quantity(&dur);
    }

    #[test]
    fn pins_wire_tags() {
        // The exact on-wire shape the OCaml serde must match.
        let q = Quantity {
            name: "p".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::State(Expr::pop("I")),
                reduce: Some(TemporalReduce::Time(TimeReduce::TimeOfMax)),
            },
        };
        assert_eq!(
            serde_json::to_string(&q).unwrap(),
            r#"{"name":"p","body":{"reduced":{"source":{"state":{"pop":"I"}},"reduce":{"time":"time_of_max"}}}}"#
        );
        // Integral unit variant, Derived, and a const scalar.
        let d = Quantity {
            name: "d".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Derived(ScalarExpr::Const(2.5)),
        };
        assert_eq!(
            serde_json::to_string(&d).unwrap(),
            r#"{"name":"d","body":{"derived":{"const":2.5}}}"#
        );
    }

    #[test]
    fn round_trips_observation_source() {
        // `first_above(observations.afp, 0)` — an Observation source.
        let q = Quantity {
            name: "first_afp".into(),
            stratum: vec![],
            dimension: None,
            body: QuantityBody::Reduced {
                source: QuantitySource::Observation { stream: "afp".into() },
                reduce: Some(TemporalReduce::Time(TimeReduce::FirstAbove(Expr::const_(0.0)))),
            },
        };
        rt_quantity(&q);
        // The externally-tagged wire shape the OCaml serde must match.
        assert_eq!(
            serde_json::to_string(&QuantitySource::Observation { stream: "afp".into() }).unwrap(),
            r#"{"observation":{"stream":"afp"}}"#
        );
    }
}
