//! Derivative entries the compiler emits into the IR: for a differentiable
//! position, the derivative of its expression with respect to each parameter
//! (or compartment, or projected value), classified so that a coefficient
//! whose derivative was not emitted is not read as a derivative of zero. Transition rates, initial conditions,
//! intervention fractions, observation arguments and σ² all carry them.
//!
//! The OCaml compiler's autodiff pass (`autodiff.ml`) classifies each
//! derivative as `Known | Omitted | Unsupported`. Its drivers reduce that to
//! the two states the IR carries:
//! a derivative expression ([`DerivEntry::Grad`]) or a coded refusal
//! ([`DerivEntry::Unsupported`]), so the fit-time gate reads the reason
//! instead of re-deriving coverage. An absent map key is a derivative of zero.
//!
//! In a transition rate's parameter gradient, autodiff's `Unsupported` class
//! (structural data a parameter cannot drive, an operand of `mod`) is the
//! compile-time error E600 and does not reach the IR, and its `Omitted` class
//! becomes a [`DerivEntry::Unsupported`] entry. In every other gradient map both
//! classes are serialized as [`DerivEntry::Unsupported`] entries. The model hash
//! (`model_hash`) leaves every gradient map out. A stored result keys on the
//! digest of its stored compiled model, which includes the serialized entry:
//! its `node` label and its `code`. The message is not serialized; it is
//! derived from the code ([`UnsupportedReason::reason_message`]), so editing
//! its wording changes no stored key.

use std::collections::HashMap;
use serde::{Deserialize, Serialize};
use crate::expr::Expr;

/// Why a parameter's derivative through a differentiable position could not be
/// emitted. The code is serialized by its snake_case name; the human-readable
/// message is derived from it at display time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnsupportedReason {
    /// The parameter drives a forcing's evaluation-time shift (`lag`). The
    /// closed forms differentiate with respect to bare `Time`, so the
    /// derivative is not emitted.
    Lag,
    /// A Periodic forcing's step value or period: a coefficient that does
    /// affect the forcing, but whose derivative is not emitted.
    PeriodicCoeff,
    /// Structural forcing data a parameter cannot drive: Piecewise /
    /// Interpolated knots and values, a spline's knots, window or period —
    /// fixed when the model is built.
    StructuralForcing,
    /// An inline-table value reached by a non-constant index.
    NonConstTableIndex,
    /// The parameter enters through `mod`, which is not differentiable.
    Mod,
    /// The parameter reaches a Binomial/BetaBinomial `n`, which is rounded to an
    /// integer and must be θ-independent.
    ParametricN,
    /// A nonsmooth function of state (`floor`/`ceil`/`abs`/`min`/`max` of a
    /// compartment) reached while differentiating a rate with respect to state
    /// (WrtPop). Its state derivative is not smooth, so a gradient method
    /// (ODE NUTS) is refused; methods that use no gradient (forward
    /// simulation, IF2, the particle filter) are unaffected.
    NonsmoothState,
}

impl UnsupportedReason {
    /// The human-readable explanation, derived from the code and neither
    /// serialized nor hashed. The fit-time preflight shows it as the refusal
    /// reason, so editing it changes the user message and no golden or stored
    /// key. Each clause completes the sentence "parameter `X` …".
    pub fn reason_message(self) -> &'static str {
        match self {
            UnsupportedReason::Lag =>
                "drives a forcing's evaluation-time shift (`lag`), whose derivative \
                 the compiler does not emit (gh#314)",
            UnsupportedReason::PeriodicCoeff =>
                "drives a Periodic forcing's step value or period, whose derivative \
                 the compiler does not emit (gh#215)",
            UnsupportedReason::StructuralForcing =>
                "drives structural forcing data — an interpolated or piecewise forcing's \
                 knots or values, or a spline's knots, window or period — fixed when the \
                 model is built and not differentiable",
            UnsupportedReason::NonConstTableIndex =>
                "selects an inline-table value through a non-constant index, whose \
                 derivative the compiler does not emit",
            UnsupportedReason::Mod =>
                "enters through `mod`, which is not differentiable",
            UnsupportedReason::ParametricN =>
                "reaches a Binomial/BetaBinomial `n`, which must be θ-independent — a \
                 constant or an observed data column (it is rounded to an integer)",
            UnsupportedReason::NonsmoothState =>
                "reaches a nonsmooth function of state (`floor`, `ceil`, `abs`, `min`, \
                 or `max` of a compartment); its state derivative is not smooth, so a \
                 gradient method cannot use it — reformulate with a smooth expression",
        }
    }
}

/// One entry in a differentiable position's per-parameter gradient map: either a
/// derivative expression, or a coded refusal.
///
/// Serialises externally-tagged, mirroring [`crate::observation::Likelihood`]:
/// `Grad` → `{"grad": <expr>}`, `Unsupported` →
/// `{"unsupported": {"node": "…", "code": "<reason>"}}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DerivEntry {
    /// A real ∂arg/∂param derivative expression.
    Grad(Expr),
    /// The derivative could not be emitted. `node` is a human-readable label
    /// of the construct, for display; `code` is the reason.
    Unsupported { node: String, code: UnsupportedReason },
}

/// `String → DerivEntry` — the raw shape shared by both keyings below. An
/// absent key is a derivative of zero; a present key is either a gradient
/// ([`DerivEntry::Grad`]) or a coded refusal ([`DerivEntry::Unsupported`]).
pub type GradMap = HashMap<String, DerivEntry>;

/// A parameter-keyed gradient map, `parameter → DerivEntry`: the keying of
/// `rate_grad`, `ic_grad`, an action's `fraction_grad`, and every observation
/// and σ² gradient. Resolved by `sim`'s `resolve_grad_map`, whose keys become
/// model-parameter indices. An alias, not a newtype: all parameter-keyed maps
/// share one resolver and one index space, so there is no confusion among
/// them for a type to prevent.
pub type ParamGradMap = GradMap;

/// A compartment-keyed gradient map, `compartment → DerivEntry`, carrying
/// `∂rate/∂compartment` (`rate_state_grad`, the `J_x` term of the ODE forward
/// sensitivity). A newtype, not an alias, because it must not be resolved by
/// `resolve_grad_map`, which looks its keys up as parameters and would
/// mis-index a compartment map without an error. It needs the compartment
/// resolver (`resolve_comp_grad_map`), and the distinct type makes passing it
/// to the parameter resolver a compile error. Serializes transparently, as the
/// bare inner map, so the wire shape matches `rate_grad`'s.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CompGradMap(pub GradMap);

impl CompGradMap {
    /// Empty when the compiler emitted no state gradient for this transition:
    /// either the compile emitted no state gradients, or every state
    /// derivative is zero. Drives `skip_serializing_if`, so an empty map is
    /// omitted from the JSON.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> std::collections::hash_map::Iter<'_, String, DerivEntry> {
        self.0.iter()
    }
}

/// A flow-binding-keyed gradient map, `binding_name → DerivEntry`, carrying
/// `∂expr/∂flow_binding` for stream-local accumulated flow bindings (`FlowBindings`).
/// A newtype, mirroring [`CompGradMap`], so it cannot be accidentally resolved
/// against parameters or compartments. Serializes transparently as the inner map.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FlowGradMap(pub GradMap);

impl FlowGradMap {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> std::collections::hash_map::Iter<'_, String, DerivEntry> {
        self.0.iter()
    }
}

/// A differentiable position: an expression paired with its per-parameter
/// classified gradient. Bundling the two into one value means a derivative
/// has a slot only beside its expression, and a new position cannot be added
/// as a bare [`Expr`] that some passes differentiate and others miss.
///
/// Serialises as the nested shape `{"expr": <expr>}` (grad omitted when empty) or
/// `{"expr": <expr>, "grad": {<param>: <DerivEntry>}}`, so a likelihood field
/// `mean: Diffable` yields `{"mean": {"expr": …, "grad": …}}` on the wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Diffable {
    pub expr: Expr,
    #[serde(default, skip_serializing_if = "GradMap::is_empty")]
    pub grad: GradMap,
    /// `∂expr/∂projected`, the factor of the observation chain rule taken
    /// through the projected value: `None` = zero (this argument does not
    /// read the projection output), `Some(Grad e)` = the derivative w.r.t.
    /// the projected value,
    /// `Some(Unsupported)` = a nonsmooth-of-projection refusal the ODE-gradient
    /// gate consumes. Sibling of `grad` (`∂expr/∂θ`); the two are the orthogonal
    /// factors of the same argument along θ and along the projection output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proj_grad: Option<DerivEntry>,
    /// `∂expr/∂flow_binding` for stream-local accumulated flow bindings referenced
    /// directly in this likelihood argument (un-inlined; `projected`'s dependence
    /// enters via `proj_grad * projection_flow_grad` to avoid double-counting).
    #[serde(default, skip_serializing_if = "FlowGradMap::is_empty")]
    pub flow_grad: FlowGradMap,
}

impl Diffable {
    /// A position with no computed gradient (an empty map reads as all zeros).
    pub fn new(expr: Expr) -> Self {
        Diffable { expr, grad: GradMap::new(), proj_grad: None, flow_grad: FlowGradMap::default() }
    }
}

/// Every differentiable position of a value, in declaration order, as
/// `(field_name, &Diffable)`. Generated by `#[derive(Differentiate)]`
/// (`differentiate-derive`): a new [`Diffable`] field enters this list — and thus
/// every consumer that iterates it (the fit-time preflight scan, the model hash)
/// — automatically. A non-`Diffable` field must carry `#[differentiate(skip)]`
/// (e.g. a Binomial `n`); an unskipped non-`Diffable` field is a compile error,
/// so a mistyped new argument can never be silently dropped. [`Expr`] therefore
/// deliberately does **not** implement this trait.
///
/// The derive folds a `Diffable` field and
/// skips a `#[differentiate(skip)]` one — this compiles and `diffables()` reports
/// exactly the differentiable position:
///
/// ```
/// // The items sit at the doctest crate root (explicit `fn main` stops rustdoc
/// // from wrapping them in a function) so the derive's `crate::Diffable` /
/// // `crate::Differentiable` paths resolve — the derive is `ir`-internal, and
/// // this shim lets it expand in an external doctest crate.
/// pub use ir::Differentiate;
/// pub use ir::deriv::{Diffable, Differentiable};
///
/// #[derive(Differentiate)]
/// struct Likelihoodish {
///     mean: Diffable,
///     #[differentiate(skip)]
///     n: ir::expr::Expr, // θ-independent, carries no gradient
/// }
///
/// fn main() {
///     let l = Likelihoodish {
///         mean: Diffable::new(ir::expr::Expr::const_(1.0)),
///         n: ir::expr::Expr::const_(3.0),
///     };
///     let names: Vec<_> = l.diffables().into_iter().map(|(name, _)| name).collect();
///     assert_eq!(names, vec!["mean"]); // `n` is skipped; `mean` is auto-included
/// }
/// ```
///
/// Without the `skip`, the same code does not compile, because the derive
/// emits `&self.n` into a `&Diffable` slot. A new argument typed `Expr` by
/// mistake is a compile error, not a dropped position. (The passing case above
/// uses the same crate-root shim, so this failure is due to the field, not the
/// paths.)
///
/// ```compile_fail
/// pub use ir::Differentiate;
/// pub use ir::deriv::{Diffable, Differentiable};
///
/// #[derive(Differentiate)]
/// struct Leaky {
///     mean: Diffable,
///     n: ir::expr::Expr, // NOT skipped, NOT `Diffable` → the derive rejects it
/// }
///
/// fn main() {}
/// ```
pub trait Differentiable {
    fn diffables(&self) -> Vec<(&'static str, &Diffable)>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Expr;

    /// Pin the exact wire shape of `DerivEntry` — the OCaml `serde.ml`
    /// (`deriv_entry_to_json`) must emit byte-identical JSON. Externally
    /// tagged, snake_case.
    #[test]
    fn deriv_entry_wire_shape_is_pinned() {
        let grad = DerivEntry::Grad(Expr::param("beta"));
        assert_eq!(
            serde_json::to_string(&grad).unwrap(),
            r#"{"grad":{"param":"beta"}}"#
        );

        let unsupp = DerivEntry::Unsupported {
            node: "time_func:seasonal".into(),
            code: UnsupportedReason::Lag,
        };
        assert_eq!(
            serde_json::to_string(&unsupp).unwrap(),
            r#"{"unsupported":{"node":"time_func:seasonal","code":"lag"}}"#
        );
    }

    /// `CompGradMap` is `#[serde(transparent)]` over the inner map, so a
    /// one-entry compartment map serializes as the bare object, the shape of
    /// `rate_grad`, not wrapped in a newtype array or object. Pins the
    /// transparent attribute and the round trip.
    #[test]
    fn comp_grad_map_wire_shape_is_transparent() {
        let mut inner = std::collections::HashMap::new();
        inner.insert("S".to_string(), DerivEntry::Grad(Expr::param("beta")));
        let cg = CompGradMap(inner);
        assert_eq!(
            serde_json::to_string(&cg).unwrap(),
            r#"{"S":{"grad":{"param":"beta"}}}"#
        );
        let back: CompGradMap =
            serde_json::from_str(&serde_json::to_string(&cg).unwrap()).unwrap();
        assert_eq!(cg, back);
    }

    #[test]
    fn unsupported_reason_wire_names() {
        for (r, s) in [
            (UnsupportedReason::Lag, "\"lag\""),
            (UnsupportedReason::PeriodicCoeff, "\"periodic_coeff\""),
            (UnsupportedReason::StructuralForcing, "\"structural_forcing\""),
            (UnsupportedReason::NonConstTableIndex, "\"non_const_table_index\""),
            (UnsupportedReason::Mod, "\"mod\""),
            (UnsupportedReason::ParametricN, "\"parametric_n\""),
        ] {
            assert_eq!(serde_json::to_string(&r).unwrap(), s);
        }
    }

    #[test]
    fn deriv_entry_round_trips() {
        for de in [
            DerivEntry::Grad(Expr::param("x")),
            DerivEntry::Unsupported { node: "n".into(), code: UnsupportedReason::Mod },
        ] {
            let json = serde_json::to_string(&de).unwrap();
            let back: DerivEntry = serde_json::from_str(&json).unwrap();
            assert_eq!(de, back);
        }
    }

    /// `Diffable` serializes as the nested shape (grad omitted when empty), the
    /// wire a likelihood field `mean: Diffable` inherits.
    #[test]
    fn diffable_wire_shape_nested_grad_skipped_when_empty() {
        let empty = Diffable::new(Expr::param("mu"));
        assert_eq!(
            serde_json::to_string(&empty).unwrap(),
            r#"{"expr":{"param":"mu"}}"#
        );

        let mut grad = GradMap::new();
        grad.insert("beta".into(), DerivEntry::Grad(Expr::const_(1.0)));
        let d = Diffable { expr: Expr::param("mu"), grad, proj_grad: None, flow_grad: FlowGradMap::default() };
        assert_eq!(
            serde_json::to_string(&d).unwrap(),
            r#"{"expr":{"param":"mu"},"grad":{"beta":{"grad":{"const":1.0}}}}"#
        );

        let back: Diffable = serde_json::from_str(&serde_json::to_string(&d).unwrap()).unwrap();
        assert_eq!(d, back);
    }

    /// The derive folds every `Diffable` field into `diffables()`, in declaration
    /// order, and skips a `#[differentiate(skip)]` field — the coverage-by-type
    /// guarantee. (A non-`Diffable` field without `skip` fails to compile; the
    /// `compile_fail` doctest on `Differentiable` checks that.)
    #[test]
    fn derive_folds_diffable_fields_and_honors_skip() {
        #[derive(crate::Differentiate)]
        struct Fake {
            mean: Diffable,
            #[differentiate(skip)]
            #[allow(dead_code)]
            n: Expr,
            dispersion: Diffable,
        }

        let f = Fake {
            mean: Diffable::new(Expr::param("mu")),
            n: Expr::const_(100.0),
            dispersion: Diffable::new(Expr::param("phi")),
        };
        let names: Vec<&str> = f.diffables().into_iter().map(|(name, _)| name).collect();
        assert_eq!(names, vec!["mean", "dispersion"], "folds Diffable fields in order, skips `n`");
    }

    /// The enum delegate forwards to the active variant's `diffables()`.
    #[test]
    fn derive_enum_delegates_to_active_variant() {
        #[derive(crate::Differentiate)]
        #[allow(dead_code)]
        struct A {
            x: Diffable,
        }
        #[derive(crate::Differentiate)]
        struct B {
            y: Diffable,
            z: Diffable,
        }
        #[derive(crate::Differentiate)]
        #[allow(dead_code)]
        enum E {
            Va(A),
            Vb(B),
        }

        let e = E::Vb(B { y: Diffable::new(Expr::param("y")), z: Diffable::new(Expr::param("z")) });
        let names: Vec<&str> = e.diffables().into_iter().map(|(name, _)| name).collect();
        assert_eq!(names, vec!["y", "z"]);
    }
}
