use serde::{Deserialize, Serialize};

// ── Operators ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Mod,
    Min,
    Max,
    Eq,
    Neq,
    Lt,
    Gt,
    Le,
    Ge,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
}

// ── Inner structs for compound variants ───────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BinOpExpr {
    pub op:    BinOp,
    pub left:  Box<Expr>,
    pub right: Box<Expr>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnOpExpr {
    pub op:  UnOp,
    pub arg: Box<Expr>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CondExpr {
    pub pred: Box<Expr>,
    pub then: Box<Expr>,
    #[serde(rename = "else")]
    pub else_: Box<Expr>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimeFuncRef {
    pub name: String,
}

/// Basis function `index` (0-based) of spline forcing `name`, at the
/// forcing's own evaluation time — t − lag, clamped to a `bspline`'s window or
/// wrapped by a `periodic_spline`'s period. ∂f/∂cₖ = Bₖ(t): the derivative
/// node the compiler emits for a spline coefficient. The compiler emits it only
/// inside a gradient map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForcingBasisRef {
    pub name: String,
    pub index: u32,
    /// Which basis; omitted when `spline`, the only space an
    /// explicit-coefficient forcing has.
    #[serde(default, skip_serializing_if = "BasisSpace::is_spline")]
    pub space: BasisSpace,
}

/// The function a `forcing_basis` node evaluates, at the forcing's clamped
/// evaluation time t_c:
/// - `Spline`: Bₖ(t_c), the k-th B-spline;
/// - `Whitened`: Wₖ(t_c)/κ = Σⱼ M_jk Bⱼ(t_c)/κ, a `smooth` forcing's k-th
///   whitened mode (κ known only to the runtime when the window is anchored);
/// - `Linear`: t_c − t_m (index 0), a `smooth` forcing's slope direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BasisSpace {
    #[default]
    Spline,
    Whitened,
    Linear,
}

impl BasisSpace {
    pub fn is_spline(&self) -> bool {
        matches!(self, BasisSpace::Spline)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableLookupExpr {
    pub table:   String,
    pub indices: Vec<Expr>,
}

// ── Wrapper structs (each has one uniquely-named field → untagged works) ──────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstExpr {
    #[serde(rename = "const")]
    pub value: f64,
}

// Bitwise PartialEq/Eq so that `Expr::Const(NaN) == Expr::Const(NaN)` (when bit
// patterns match) and `Const(0.0) != Const(-0.0)`. Derived PartialEq would
// inherit IEEE 754 float semantics (NaN != NaN, 0.0 == -0.0), neither of which
// is correct for IR-equality purposes — two ASTs that differ only in NaN
// payload or zero sign should be observably distinct.
impl PartialEq for ConstExpr {
    fn eq(&self, other: &Self) -> bool {
        self.value.to_bits() == other.value.to_bits()
    }
}
impl Eq for ConstExpr {}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamExpr {
    pub param: String,
}

/// `{"const_ref": "<name>"}` — reference to a model constant (an entry of
/// `Model.constants`: a typed `let` with a constant body) by name. Not a
/// parameter: no command can set or estimate it, and its derivative with
/// respect to every parameter is zero. Resolved to its value at
/// `CompiledModel::new`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstRefExpr {
    pub const_ref: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopExpr {
    pub pop: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopSumExpr {
    pub pop_sum: Vec<String>,
}

/// `{"reduce": [<expr>, …]}` — n-ary sum over already-substituted terms, the
/// lowering of `sum(...)` over a dimension. A left-nested `BinOp(Add)` chain
/// would nest as deep as the number of terms, and a large sum would exceed
/// serde_json's recursion limit on reading. Evaluated as a left fold, to match
/// the OCaml `List.fold_left (+)` order bit for bit. Sum only; there is no
/// n-ary product.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReduceWrap {
    pub reduce: Vec<Expr>,
}

/// `{"binding_ref": "<name>"}` — reference to a model-level `Binding` by name.
/// Resolved to a slot at `CompiledModel::new` (like `Param`/`Pop`) and
/// evaluated on-demand from the binding's body. Hoisted FOI aggregates (N[l],
/// I_agg[l], spatial force F[l]) are defined once in `Model.bindings` instead of
/// being inlined into every (patch,age) rate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BindingRefWrap {
    pub binding_ref: String,
}

/// `{"per_eval_ref": "<name>"}` — reference to a model-level `per_eval_binding`
/// by name. Like `BindingRefWrap`, but the body reads only parameters and
/// tables, so it is constant along a trajectory and is cached once per
/// parameter vector instead of evaluated per step. Produced by the compiler's
/// loop-invariant code motion (LICM) pass, which is on by default; absent when
/// LICM is disabled (`--no-licm`) or the model has nothing to hoist.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerEvalRefWrap {
    pub per_eval_ref: String,
}

/// `{"time": null}` — unit value serialises to JSON null.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimeExpr {
    pub time: (),
}

/// `{"dt": null}` — the runtime integrator step. Has dimension `T`, as
/// `time` does. The evaluator reads it from `EvalCtx.dt`, which the backend
/// sets from its step size (`SMCConfig.dt` or the backend config's `dt`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DtExpr {
    pub dt: (),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BinOpWrap {
    pub bin_op: BinOpExpr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnOpWrap {
    pub un_op: UnOpExpr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CondWrap {
    pub cond: CondExpr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimeFuncWrap {
    pub time_func: TimeFuncRef,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForcingBasisWrap {
    pub forcing_basis: ForcingBasisRef,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableLookupWrap {
    pub table_lookup: TableLookupExpr,
}

/// `{"projected": null}` — used inside likelihood expressions to reference the
/// projection output.  Only valid in observation model likelihood fields; the
/// validator will flag it elsewhere.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectedExpr {
    pub projected: (),
}

/// `{"obs_column_ref": "<col>"}` — a per-observation auxiliary data column
/// referenced by name in a likelihood (e.g. binomial `n = tested`). Only valid
/// in observation-model likelihood fields; the Rust binder resolves the name
/// against the enclosing stream's bound aux columns and fills its value per
/// observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObsColumnRefExpr {
    pub obs_column_ref: String,
}

/// `{"obs_flow_ref": "<binding>"}` — a stream-local accumulated flow binding
/// referenced by name inside its enclosing observation stream's `projected` or
/// likelihood expression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObsFlowRefExpr {
    pub obs_flow_ref: String,
}

/// `{"obs_anchor": "last_obs"}` / `{"obs_anchor": {"anchor": …, "offset": …}}` —
/// an observation anchor ± a constant offset folded by the compiler.
///
/// It has no value until a run binds its data. The runtime resolver
/// substitutes a `Const` for each one before the model is compiled;
/// `CompiledModel::new` refuses a model that still carries one in any forcing
/// expression, and the evaluator returns an error rather than a number if one
/// reaches it. The compiler emits it into a forcing `breakpoints` list and
/// nowhere else (the DSL accepts an anchor only under that key), so it is a
/// knot of a forcing, not a value in the dynamics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObsAnchorWrap {
    pub obs_anchor: crate::anchor::AnchoredTime,
}

/// Per-expression dimensional escape. Asserts that the wrapped
/// subexpression has dimension `(dim_p, dim_t)` without the
/// dim-checker verifying — the programmer takes responsibility.
/// Runtime semantics: identity — the evaluator unwraps `inner` and
/// returns its value. Language: `docs/camdl-language-spec.md` §2.2.2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UncheckedDimExpr {
    pub inner:  Box<Expr>,
    pub dim:    (i32, i32),
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UncheckedDimWrap {
    pub unchecked_dim: UncheckedDimExpr,
}

/// A unit literal such as `0.2 'per_day`: a known constant of dimension
/// `dim = (P exponent, T exponent)` whose `value` the compiler has already
/// scaled into the model's `time_unit`. `unit` is the literal's unit name
/// (`"per_day"`), kept for audit. Unlike [`UncheckedDimExpr`] the dimension is
/// a checked fact, not an assertion. Runtime semantics: evaluates to `value`;
/// its derivative is zero.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnitLiteralExpr {
    pub value: f64,
    pub dim:   (i32, i32),
    pub unit:  String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnitLiteralWrap {
    pub unit_literal: UnitLiteralExpr,
}

// ── Expression ────────────────────────────────────────────────────────────────

/// Pure, total, first-order expression language.  Each variant serialises to
/// a JSON object whose sole key unambiguously identifies the variant.
///
/// **Serialization** uses `#[serde(untagged)]`, which for a newtype-variant
/// enum simply emits the inner wrapper — i.e. the single-key object
/// (`{"const": …}`, `{"bin_op": …}`).
///
/// **Deserialization** is hand-written below (see `impl Deserialize`), not
/// derived. Derived `untagged` deserialization buffers every node into an
/// owned `serde::private::de::Content` value and tries each variant in turn,
/// cloning and dropping the buffer per node, which is costly for a deep,
/// large AST. The single map key already names the variant, so the manual
/// impl dispatches on it in one streaming pass with no buffering. The JSON is
/// the same in both directions; the round-trip tests below pin it.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Expr {
    Const(ConstExpr),
    Param(ParamExpr),
    ConstRef(ConstRefExpr),
    Pop(PopExpr),
    PopSum(PopSumExpr),
    Time(TimeExpr),
    Dt(DtExpr),
    BinOp(BinOpWrap),
    UnOp(UnOpWrap),
    Cond(CondWrap),
    TimeFunc(TimeFuncWrap),
    TableLookup(TableLookupWrap),
    Projected(ProjectedExpr),
    UncheckedDim(UncheckedDimWrap),
    UnitLiteral(UnitLiteralWrap),
    Reduce(ReduceWrap),
    BindingRef(BindingRefWrap),
    PerEvalRef(PerEvalRefWrap),
    ObsColumnRef(ObsColumnRefExpr),
    ObsFlowRef(ObsFlowRefExpr),
    ObsAnchor(ObsAnchorWrap),
    ForcingBasis(ForcingBasisWrap),
}

// ── What only a simulation supplies ───────────────────────────────────────────

/// A leaf whose value only a running simulation, or a run's data, supplies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunStateRead {
    /// A compartment's count, by its expanded name.
    Compartment(String),
    /// `dt`, the integrator's step.
    StepSize,
    /// `projected`, an observation projection's output.
    Projected,
    /// A per-observation auxiliary data column.
    ObservedColumn(String),
    /// A stream-local accumulated flow binding.
    ObservedFlow(String),
    /// An observation anchor, resolved only once a run binds its data.
    ObservationAnchor,
    /// A `BindingRef` or `PerEvalRef` to a name `bindings` does not hold.
    UnknownBinding(String),
}

/// The first leaf of `expr`, in evaluation order, whose value only a running
/// simulation supplies, following `BindingRef` and `PerEvalRef` into their
/// bodies in `bindings` and `per_eval`. `None` when `expr` is a function of
/// `t`, parameters, forcings, tables and constants alone, and so has a value
/// at each time without a simulation.
///
/// The match has no wildcard arm: a new expression node is classified here
/// before it compiles.
pub fn run_state_read(
    expr: &Expr,
    bindings: &[crate::model::Binding],
    per_eval: &[crate::model::Binding],
) -> Option<RunStateRead> {
    let read = |e: &Expr| run_state_read(e, bindings, per_eval);
    let body = |name: &str, table: &[crate::model::Binding]| match table.iter().find(|b| b.name == name) {
        Some(b) => run_state_read(&b.expr, bindings, per_eval),
        None => Some(RunStateRead::UnknownBinding(name.to_string())),
    };
    match expr {
        Expr::Pop(w) => Some(RunStateRead::Compartment(w.pop.clone())),
        Expr::PopSum(w) => w.pop_sum.first().map(|c| RunStateRead::Compartment(c.clone())),
        Expr::Dt(_) => Some(RunStateRead::StepSize),
        Expr::Projected(_) => Some(RunStateRead::Projected),
        Expr::ObsColumnRef(w) => Some(RunStateRead::ObservedColumn(w.obs_column_ref.clone())),
        Expr::ObsFlowRef(w) => Some(RunStateRead::ObservedFlow(w.obs_flow_ref.clone())),
        Expr::ObsAnchor(_) => Some(RunStateRead::ObservationAnchor),
        Expr::BindingRef(w) => body(&w.binding_ref, bindings),
        Expr::PerEvalRef(w) => body(&w.per_eval_ref, per_eval),
        Expr::BinOp(w) => read(&w.bin_op.left).or_else(|| read(&w.bin_op.right)),
        Expr::UnOp(w) => read(&w.un_op.arg),
        Expr::Cond(w) => read(&w.cond.pred)
            .or_else(|| read(&w.cond.then))
            .or_else(|| read(&w.cond.else_)),
        Expr::TableLookup(w) => w.table_lookup.indices.iter().find_map(read),
        Expr::UncheckedDim(w) => read(&w.unchecked_dim.inner),
        Expr::Reduce(w) => w.reduce.iter().find_map(read),
        Expr::Const(_)
        | Expr::Param(_)
        | Expr::ConstRef(_)
        | Expr::Time(_)
        | Expr::TimeFunc(_)
        | Expr::UnitLiteral(_)
        | Expr::ForcingBasis(_) => None,
    }
}

// ── Convenience constructors ──────────────────────────────────────────────────

impl Expr {
    pub fn const_(v: f64) -> Self {
        Expr::Const(ConstExpr { value: v })
    }
    pub fn param(name: impl Into<String>) -> Self {
        Expr::Param(ParamExpr { param: name.into() })
    }
    pub fn const_ref(name: impl Into<String>) -> Self {
        Expr::ConstRef(ConstRefExpr { const_ref: name.into() })
    }
    pub fn pop(name: impl Into<String>) -> Self {
        Expr::Pop(PopExpr { pop: name.into() })
    }
    pub fn pop_sum(names: Vec<String>) -> Self {
        Expr::PopSum(PopSumExpr { pop_sum: names })
    }
    pub fn time() -> Self {
        Expr::Time(TimeExpr { time: () })
    }
    pub fn dt() -> Self {
        Expr::Dt(DtExpr { dt: () })
    }
    pub fn bin_op(op: BinOp, left: Expr, right: Expr) -> Self {
        Expr::BinOp(BinOpWrap {
            bin_op: BinOpExpr { op, left: Box::new(left), right: Box::new(right) },
        })
    }
    pub fn un_op(op: UnOp, arg: Expr) -> Self {
        Expr::UnOp(UnOpWrap {
            un_op: UnOpExpr { op, arg: Box::new(arg) },
        })
    }
    pub fn reduce(terms: Vec<Expr>) -> Self {
        Expr::Reduce(ReduceWrap { reduce: terms })
    }
    pub fn binding_ref(name: impl Into<String>) -> Self {
        Expr::BindingRef(BindingRefWrap { binding_ref: name.into() })
    }
    pub fn per_eval_ref(name: impl Into<String>) -> Self {
        Expr::PerEvalRef(PerEvalRefWrap { per_eval_ref: name.into() })
    }
    pub fn obs_column_ref(name: impl Into<String>) -> Self {
        Expr::ObsColumnRef(ObsColumnRefExpr { obs_column_ref: name.into() })
    }
    pub fn obs_flow_ref(name: impl Into<String>) -> Self {
        Expr::ObsFlowRef(ObsFlowRefExpr { obs_flow_ref: name.into() })
    }
    pub fn obs_anchor(a: crate::anchor::AnchoredTime) -> Self {
        Expr::ObsAnchor(ObsAnchorWrap { obs_anchor: a })
    }
}

// ── Hand-written Deserialize (single-pass, no Content buffering) ──────────────
//
// Every `Expr` node is a single-key object whose key names the variant, so the
// visitor reads that one key and dispatches, with no per-node buffering. See
// the doc comment on `Expr`.
//
// Adding or renaming an `Expr` variant requires a match arm below as well as
// the enum variant (Serialize is derived), on top of the cross-language
// changes a new variant needs (OCaml `ir.ml`, `ir/schema.json`). A missing arm
// sends that node's key to the `other =>` error, and
// `roundtrips_every_variant_and_a_deep_nesting` fails, because Serialize emits
// a key the Deserialize rejects. An externally tagged representation (renamed
// variants, no wrapper structs) would let the derive handle both directions
// and remove this second place to edit.
impl<'de> Deserialize<'de> for Expr {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::{self, MapAccess, Visitor};
        use std::fmt;

        struct ExprVisitor;

        impl<'de> Visitor<'de> for ExprVisitor {
            type Value = Expr;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str(
                    "a camdl expression node: a single-key JSON object whose key names \
                     the node kind (e.g. \"const\", \"pop\", \"bin_op\")",
                )
            }

            fn visit_map<A>(self, mut map: A) -> Result<Expr, A::Error>
            where
                A: MapAccess<'de>,
            {
                let key: String = map.next_key()?.ok_or_else(|| {
                    de::Error::custom(
                        "expected a single-key expression object, found an empty object",
                    )
                })?;

                // `()`-valued variants (time/dt/projected) serialise as null;
                // deserialising into `()` enforces that the value is null.
                let expr = match key.as_str() {
                    "const" => Expr::Const(ConstExpr { value: map.next_value()? }),
                    "param" => Expr::Param(ParamExpr { param: map.next_value()? }),
                    "const_ref" => Expr::ConstRef(ConstRefExpr { const_ref: map.next_value()? }),
                    "pop" => Expr::Pop(PopExpr { pop: map.next_value()? }),
                    "pop_sum" => Expr::PopSum(PopSumExpr { pop_sum: map.next_value()? }),
                    "time" => {
                        map.next_value::<()>()?;
                        Expr::Time(TimeExpr { time: () })
                    }
                    "dt" => {
                        map.next_value::<()>()?;
                        Expr::Dt(DtExpr { dt: () })
                    }
                    "bin_op" => Expr::BinOp(BinOpWrap { bin_op: map.next_value()? }),
                    "un_op" => Expr::UnOp(UnOpWrap { un_op: map.next_value()? }),
                    "cond" => Expr::Cond(CondWrap { cond: map.next_value()? }),
                    "time_func" => {
                        Expr::TimeFunc(TimeFuncWrap { time_func: map.next_value()? })
                    }
                    "table_lookup" => {
                        Expr::TableLookup(TableLookupWrap { table_lookup: map.next_value()? })
                    }
                    "projected" => {
                        map.next_value::<()>()?;
                        Expr::Projected(ProjectedExpr { projected: () })
                    }
                    "unchecked_dim" => {
                        Expr::UncheckedDim(UncheckedDimWrap { unchecked_dim: map.next_value()? })
                    }
                    "unit_literal" => {
                        Expr::UnitLiteral(UnitLiteralWrap { unit_literal: map.next_value()? })
                    }
                    "reduce" => Expr::Reduce(ReduceWrap { reduce: map.next_value()? }),
                    "binding_ref" => Expr::BindingRef(BindingRefWrap { binding_ref: map.next_value()? }),
                    "per_eval_ref" => Expr::PerEvalRef(PerEvalRefWrap { per_eval_ref: map.next_value()? }),
                    "obs_column_ref" => {
                        Expr::ObsColumnRef(ObsColumnRefExpr { obs_column_ref: map.next_value()? })
                    }
                    "obs_flow_ref" => {
                        Expr::ObsFlowRef(ObsFlowRefExpr { obs_flow_ref: map.next_value()? })
                    }
                    "obs_anchor" => {
                        Expr::ObsAnchor(ObsAnchorWrap { obs_anchor: map.next_value()? })
                    }
                    "forcing_basis" => {
                        Expr::ForcingBasis(ForcingBasisWrap { forcing_basis: map.next_value()? })
                    }
                    other => {
                        return Err(de::Error::custom(format!(
                            "unknown expression node kind '{other}' (expected one of: const, \
                             param, const_ref, pop, pop_sum, time, dt, bin_op, un_op, cond, time_func, \
                             table_lookup, projected, unchecked_dim, unit_literal, reduce, binding_ref, \
                             per_eval_ref, obs_column_ref, obs_anchor, forcing_basis)"
                        )))
                    }
                };

                // Single-key invariant: a second key means malformed IR. Reject
                // rather than silently ignore it ("no loose semantics").
                if let Some(extra) = map.next_key::<String>()? {
                    return Err(de::Error::custom(format!(
                        "expression node '{key}' has an unexpected extra key '{extra}'; \
                         each expression object must have exactly one key"
                    )));
                }

                Ok(expr)
            }
        }

        deserializer.deserialize_map(ExprVisitor)
    }
}

#[cfg(test)]
mod deserialize_tests {
    use super::*;

    fn roundtrip(e: &Expr) {
        let json = serde_json::to_string(e).expect("serialize");
        let back: Expr = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(*e, back, "round-trip changed value; json was {json}");
    }

    #[test]
    fn roundtrips_every_variant_and_a_deep_nesting() {
        // Each leaf variant.
        for e in [
            Expr::const_(1.5),
            Expr::const_(-0.0),
            Expr::param("beta"),
            Expr::const_ref("omega"),
            Expr::pop("S_patch1_age_0_4"),
            Expr::pop_sum(vec!["S".into(), "E".into(), "I".into()]),
            Expr::time(),
            Expr::dt(),
            Expr::Projected(ProjectedExpr { projected: () }),
            Expr::TimeFunc(TimeFuncWrap { time_func: TimeFuncRef { name: "school".into() } }),
            Expr::TableLookup(TableLookupWrap {
                table_lookup: TableLookupExpr { table: "W".into(), indices: vec![Expr::const_(3.0)] },
            }),
            Expr::reduce(vec![Expr::const_(1.0), Expr::param("kappa"), Expr::pop("I_p1")]),
            Expr::reduce(vec![]), // empty sum (= 0)
            Expr::binding_ref("N_patch1"),
            Expr::obs_column_ref("tested"),
            Expr::obs_flow_ref("adults"),
            Expr::per_eval_ref("__licm_0"), // the LICM variant
            // Observation anchors, both wire forms.
            Expr::obs_anchor(crate::anchor::AnchoredTime::bare(crate::anchor::ObsAnchor::Last)),
            Expr::obs_anchor(crate::anchor::AnchoredTime {
                anchor: crate::anchor::ObsAnchor::First,
                offset: -7.0,
            }),
            Expr::ForcingBasis(ForcingBasisWrap {
                forcing_basis: ForcingBasisRef { name: "log_beta".into(), index: 2, space: BasisSpace::Spline },
            }),
            Expr::ForcingBasis(ForcingBasisWrap {
                forcing_basis: ForcingBasisRef { name: "log_beta".into(), index: 0, space: BasisSpace::Whitened },
            }),
        ] {
            roundtrip(&e);
        }

        // A deep tree exercising every compound variant (BinOp/UnOp/Cond/
        // UncheckedDim) and recursion through Box<Expr>.
        let cond = Expr::Cond(CondWrap {
            cond: CondExpr {
                pred: Box::new(Expr::bin_op(BinOp::Gt, Expr::pop("I"), Expr::const_(0.0))),
                then: Box::new(Expr::bin_op(BinOp::Mul, Expr::param("gamma"), Expr::pop("I"))),
                else_: Box::new(Expr::const_(0.0)),
            },
        });
        let escaped = Expr::UncheckedDim(UncheckedDimWrap {
            unchecked_dim: UncheckedDimExpr {
                inner: Box::new(Expr::un_op(UnOp::Exp, Expr::time())),
                dim: (1, -1),
                reason: "test".into(),
            },
        });
        let lit = Expr::UnitLiteral(UnitLiteralWrap {
            unit_literal: UnitLiteralExpr { value: 7.0, dim: (0, 1), unit: "weeks".into() },
        });
        let tree = Expr::bin_op(BinOp::Add, Expr::bin_op(BinOp::Mul, cond, lit), escaped);
        roundtrip(&tree);
    }

    #[test]
    fn deserializes_existing_json_shapes() {
        // The exact on-disk shapes the OCaml compiler emits.
        assert_eq!(
            serde_json::from_str::<Expr>(r#"{"const": 2.5}"#).unwrap(),
            Expr::const_(2.5)
        );
        assert_eq!(serde_json::from_str::<Expr>(r#"{"time": null}"#).unwrap(), Expr::time());
        assert_eq!(
            serde_json::from_str::<Expr>(r#"{"unit_literal":{"value":0.2,"dim":[0,-1],"unit":"per_day"}}"#)
                .unwrap(),
            Expr::UnitLiteral(UnitLiteralWrap {
                unit_literal: UnitLiteralExpr { value: 0.2, dim: (0, -1), unit: "per_day".into() },
            })
        );
        assert_eq!(
            serde_json::from_str::<Expr>(r#"{"bin_op":{"op":"mul","left":{"param":"R0"},"right":{"pop":"S"}}}"#).unwrap(),
            Expr::bin_op(BinOp::Mul, Expr::param("R0"), Expr::pop("S"))
        );
    }

    #[test]
    fn rejects_malformed_nodes() {
        // Unknown kind, empty object, and the single-key-invariant violation
        // must all be hard errors. A derived untagged impl would ignore the
        // extra key on a multi-key object.
        assert!(serde_json::from_str::<Expr>(r#"{"bogus": 1}"#).is_err(), "unknown key");
        assert!(serde_json::from_str::<Expr>("{}").is_err(), "empty object");
        assert!(
            serde_json::from_str::<Expr>(r#"{"const": 1.0, "param": "x"}"#).is_err(),
            "multi-key object"
        );
    }
}
