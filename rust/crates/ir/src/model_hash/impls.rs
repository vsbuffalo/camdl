//! Hand-written `ContentAddressed` impls for the `ir` type tree reachable
//! from [`crate::Model`].
//!
//! Why hand-written, not derived: the tree's nested types are pervaded by
//! `HashMap<String, f64>`, `HashMap<String, Vec<String>>`
//! (`compartment_dims`), and raw `f64`, and hashing the IR via serde bytes
//! would be unsound (NaN → `null`, `HashMap` order not guaranteed sorted).
//!
//! The compiler-derived gradient maps (`rate_grad`, `rate_state_grad`,
//! `sigma_sq_grad`, `projection_state_grad`, `ic_grad`, each obs `Diffable`'s
//! `grad` / `proj_grad`, and an action's `*_grad`) are not hashed: they are
//! autodiff of rates and arguments the hash already covers, so a full compile
//! and a `--no-state-grad` compile of one source are one model. The model's
//! name, quantities and contrasts are not hashed either: they are a label and
//! reporting, not what the engine runs.
//!
//! Two policies applied throughout:
//!
//! - **Structural IR floats.** Every raw `f64` is hashed via
//!   [`CanonicalHasher::write_f64_bits`] (raw `to_bits`), keeping `±0.0`
//!   and NaN payloads distinct — matching the IR's own `ConstExpr::PartialEq`
//!   (`expr.rs`), which compares `to_bits()` precisely so two ASTs differing
//!   only in zero sign or NaN payload are observably distinct. A
//!   finite-float encoding would erase that distinction and could not hash a
//!   NaN-bearing constant at all.
//! - **Sorted maps.** Every `HashMap`/`BTreeMap` is hashed in sorted key
//!   order (`compartment_dims` is a `HashMap` inside the IR).
//!
//! `Expr` is a `Box`-recursive tree. `eval_expr` already recurses it, so a
//! recursive `hash_into` reaches the same stack depth as evaluating the
//! expression does.

use crate::deriv::Diffable;
use crate::Differentiable;
use crate::anchor::AnchoredTime;
use crate::expr::{
    BinOp, BinOpExpr, BinOpWrap, BindingRefWrap, CondExpr, CondWrap, ConstExpr, ConstRefExpr,
    DtExpr, Expr,
    BasisSpace, ForcingBasisRef, ForcingBasisWrap,
    ObsAnchorWrap, ObsColumnRefExpr, ObsFlowRefExpr, ParamExpr, PerEvalRefWrap, PopExpr, PopSumExpr,
    ProjectedExpr, ReduceWrap, TableLookupExpr, TableLookupWrap, TimeExpr, TimeFuncRef,
    TimeFuncWrap, UnOp, UnOpExpr, UnOpWrap, UncheckedDimExpr, UncheckedDimWrap, UnitLiteralExpr,
    UnitLiteralWrap,
};
use crate::intervention::{
    AbsoluteTransfer, Action, AddAction, CmpOp, FractionTransfer, GroupedAmount, GroupedTransfer,
    SetAction, FireSource, Intervention, InterventionKind,
    InterventionSchedule, ObsReducer, ReactiveTrigger, RecurringSchedule, ScheduleEntry,
    TriggerExpr, TriggerQuantity, TriggerThreshold,
};
use crate::model::{
    BalanceSpec, Binding, Compartment, CompartmentKind, DerivedCompartment, Dimension, InitCountLaw,
    InitRealLaw, InitSpec, InitialConditions,
    Model, ModelStructure, OutputConfig, OutputSchedule, Preset, RegularOutputSchedule,
    SimulationConfig,
};
use crate::observation::{
    BernoulliLikelihood, BetaBinomialLikelihood, BetaLikelihood, BinomialLikelihood,
    NegBinomialLikelihood, NormalLikelihood, PoissonLikelihood,
    ZeroInflatedNegBinomialLikelihood, ColumnRole, Covers, Likelihood, ObsColumn, ObsFlowBinding,
    ObservationModel, ObservationSchedule, Projection, RegularSchedule, StratumKey,
};
use crate::ode_equation::OdeEquation;
use crate::parameter::{
    BetaPrior, ExponentialPrior, GammaPrior, HalfNormalPrior, LogNormalPrior, LogUniformPrior,
    Constant, NormalPrior, TruncatedNormalPrior, UniformPrior, HierarchicalKind, HierarchicalPrior, ParamKind, ParamValue, Parameter, PriorDist, PriorSpec,
};
use crate::table::{CellCount, ExternalTable, OobPolicy, Table, TableAxis, TableDefault, TableValues};
use crate::time_func::{
    BSpline, BSplineKnots, ExternalSeries, Fourier, InterpMethod, InterpSource, Interpolated,
    Periodic, PeriodicSpline, Piecewise, SeriesKey,
    Sinusoidal, SplineCoefs, SplineLink, TimeFuncKind, TimeFunction,
};
use crate::transition::{
    DrawMethod, GammaComponent, NoiseProcess, StoichiometryEntry, Transition, TransitionLineage,
    TransitionMetadata, VarianceAllocation,
};

use super::hash::{CanonicalHasher, ContentAddressed};

/// The schema version every IR type's header writes. A change to how a field
/// is hashed changes it, and with it every model hash. The IR's own content
/// version is `ir_version`; this is the version of its hashing, which is
/// independent.
const SV: u16 = 4;

/// Write the per-type domain-separation header: tag + schema version.
fn header(h: &mut CanonicalHasher, tag: &str) {
    h.write_type_tag(tag);
    h.write_schema_version(SV);
}

/// Hash an `Option<f64>` under the structural-float policy (Option is
/// generic over `ContentAddressed`, but `f64` deliberately is not, so the
/// f64-valued options are spelled out here).
fn hash_opt_f64(h: &mut CanonicalHasher, x: &Option<f64>) {
    match x {
        None => h.write_u8(0),
        Some(v) => {
            h.write_u8(1);
            h.write_f64_bits(*v);
        }
    }
}

// ── deriv.rs ─────────────────────────────────────────────────────────────────
//
// The gradient maps (`rate_grad`, `rate_state_grad`, `sigma_sq_grad`,
// `projection_state_grad`, `ic_grad`, obs `grad` / `proj_grad`) are not hashed
// (module doc).

impl ContentAddressed for Diffable {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let Diffable { expr, grad: _, proj_grad: _, flow_grad: _ } = self;
        header(h, "ir::deriv::Diffable");
        // Only the semantic argument `expr` is identity. The classified gradient
        // maps `grad` (∂arg/∂θ) and `proj_grad` (∂arg/∂projected) are
        // compiler-derived — autodiff of `expr` over the already-hashed
        // params/forcings — so they are not hashed, as the rate gradients
        // below are not.
        expr.hash_into(h);
    }
}

// ── expr.rs ──────────────────────────────────────────────────────────────────

impl ContentAddressed for BinOp {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::expr::BinOp");
        let idx: u32 = match self {
            BinOp::Add => 0,
            BinOp::Sub => 1,
            BinOp::Mul => 2,
            BinOp::Div => 3,
            BinOp::Pow => 4,
            BinOp::Mod => 5,
            BinOp::Min => 6,
            BinOp::Max => 7,
            BinOp::Eq => 8,
            BinOp::Neq => 9,
            BinOp::Lt => 10,
            BinOp::Gt => 11,
            BinOp::Le => 12,
            BinOp::Ge => 13,
        };
        h.write_u32(idx);
    }
}

impl ContentAddressed for UnOp {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::expr::UnOp");
        let idx: u32 = match self {
            UnOp::Neg => 0,
            UnOp::Exp => 1,
            UnOp::Log => 2,
            UnOp::Sqrt => 3,
            UnOp::Abs => 4,
            UnOp::Floor => 5,
            UnOp::Ceil => 6,
            UnOp::Sin => 7,
            UnOp::Cos => 8,
            UnOp::Tanh => 9,
        };
        h.write_u32(idx);
    }
}

impl ContentAddressed for Expr {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::expr::Expr");
        // Variant index in declaration order, then the meaningful payload —
        // the single-field wrapper structs (ConstExpr, BinOpWrap, …) are
        // inlined; the variant index already provides domain separation.
        //
        // Every payload is destructured exhaustively, down through the wrapper
        // structs, so a field added to any of them is a compile error here
        // rather than a silently unhashed field (two models differing only in
        // it would otherwise share a hash).
        match self {
            Expr::Const(ConstExpr { value }) => {
                h.write_u32(0);
                // Structural float: raw bits, ±0.0/NaN-distinct.
                h.write_f64_bits(*value);
            }
            Expr::Param(ParamExpr { param }) => {
                h.write_u32(1);
                h.write_str(param);
            }
            Expr::Pop(PopExpr { pop }) => {
                h.write_u32(2);
                h.write_str(pop);
            }
            Expr::PopSum(PopSumExpr { pop_sum }) => {
                h.write_u32(3);
                pop_sum.hash_into(h);
            }
            // `time: ()` is the serde marker for the nullary node; it carries
            // no value.
            Expr::Time(TimeExpr { time: () }) => {
                h.write_u32(4);
            }
            // `dt: ()` likewise.
            Expr::Dt(DtExpr { dt: () }) => {
                h.write_u32(5);
            }
            Expr::BinOp(BinOpWrap { bin_op: BinOpExpr { op, left, right } }) => {
                h.write_u32(6);
                op.hash_into(h);
                left.hash_into(h);
                right.hash_into(h);
            }
            Expr::UnOp(UnOpWrap { un_op: UnOpExpr { op, arg } }) => {
                h.write_u32(7);
                op.hash_into(h);
                arg.hash_into(h);
            }
            Expr::Cond(CondWrap { cond: CondExpr { pred, then, else_ } }) => {
                h.write_u32(8);
                pred.hash_into(h);
                then.hash_into(h);
                else_.hash_into(h);
            }
            Expr::TimeFunc(TimeFuncWrap { time_func: TimeFuncRef { name } }) => {
                h.write_u32(9);
                h.write_str(name);
            }
            Expr::TableLookup(TableLookupWrap {
                table_lookup: TableLookupExpr { table, indices },
            }) => {
                h.write_u32(10);
                h.write_str(table);
                indices.hash_into(h);
            }
            // `projected: ()` likewise.
            Expr::Projected(ProjectedExpr { projected: () }) => {
                h.write_u32(11);
            }
            Expr::UncheckedDim(UncheckedDimWrap {
                unchecked_dim: UncheckedDimExpr { inner, dim, reason },
            }) => {
                h.write_u32(12);
                inner.hash_into(h);
                dim.hash_into(h);
                h.write_str(reason);
            }
            Expr::Reduce(ReduceWrap { reduce }) => {
                h.write_u32(13);
                reduce.hash_into(h);
            }
            Expr::BindingRef(BindingRefWrap { binding_ref }) => {
                h.write_u32(14);
                h.write_str(binding_ref);
            }
            Expr::ObsColumnRef(ObsColumnRefExpr { obs_column_ref }) => {
                h.write_u32(15);
                h.write_str(obs_column_ref);
            }
            // Each variant's index is permanent; a new variant takes the next
            // unused one, so existing nodes keep their hash.
            //
            // The name is the hoisting pass's numbering, which also counts
            // subtrees hoisted out of gradient expressions, so it is not
            // identity. Inside a model the reference is hashed as the digest of
            // the subtree it names. The node stays distinct from that subtree
            // written inline (variant 16 and the marker byte). Outside a model,
            // or for a name the model does not hold (which `ir::validate`
            // refuses), the name is all there is.
            Expr::PerEvalRef(PerEvalRefWrap { per_eval_ref }) => {
                h.write_u32(16);
                match h.hoisted_body(per_eval_ref) {
                    Some(body) => {
                        h.write_u8(1);
                        body.hash_into(h);
                    }
                    None => {
                        h.write_u8(0);
                        h.write_str(per_eval_ref);
                    }
                }
            }
            // Anchor and offset both enter, so two forcing forks that
            // differ only in offset are different content.
            Expr::ObsAnchor(ObsAnchorWrap { obs_anchor: AnchoredTime { anchor, offset } }) => {
                h.write_u32(17);
                h.write_str(anchor.as_str());
                h.write_f64_bits(*offset);
            }
            // A model-constant reference. The name is hashed here and the value
            // with `Model.constants`, so changing a constant's value re-keys.
            Expr::ConstRef(ConstRefExpr { const_ref }) => {
                h.write_u32(18);
                h.write_str(const_ref);
            }
            Expr::ForcingBasis(ForcingBasisWrap { forcing_basis: ForcingBasisRef { name, index, space } }) => {
                h.write_u32(19);
                h.write_str(name);
                index.hash_into(h);
                h.write_u32(match space {
                    BasisSpace::Spline => 0,
                    BasisSpace::Whitened => 1,
                    BasisSpace::Linear => 2,
                });
            }
            // A unit literal. The unit name enters with the value: `7 'days`
            // and `1 'weeks` are written differently and stay different
            // content.
            Expr::UnitLiteral(UnitLiteralWrap { unit_literal: UnitLiteralExpr { value, dim, unit } }) => {
                h.write_u32(20);
                h.write_f64_bits(*value);
                dim.hash_into(h);
                h.write_str(unit);
            }
            Expr::ObsFlowRef(ObsFlowRefExpr { obs_flow_ref }) => {
                h.write_u32(21);
                h.write_str(obs_flow_ref);
            }
        }
    }
}

// ── transition.rs ────────────────────────────────────────────────────────────

impl ContentAddressed for StoichiometryEntry {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let StoichiometryEntry(compartment, delta) = self;
        header(h, "ir::transition::StoichiometryEntry");
        h.write_str(compartment);
        h.write_i64(*delta);
    }
}

impl ContentAddressed for TransitionMetadata {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let TransitionMetadata { origin_kind, source_compartment, dest_compartment } = self;
        header(h, "ir::transition::TransitionMetadata");
        origin_kind.hash_into(h);
        source_compartment.hash_into(h);
        dest_compartment.hash_into(h);
    }
}

impl ContentAddressed for GammaComponent {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let GammaComponent {
            // Descriptive component label does not alter the mathematical
            // process; component order (vector position), fraction expression,
            // and consumer indices are what determine RNG draws and covariance.
            name: _,
            fraction,
            consumers,
        } = self;
        header(h, "ir::transition::GammaComponent");
        fraction.hash_into(h);
        // Consumer indices (in order) enter identity.
        h.write_len(consumers.len() as u64);
        for &idx in consumers {
            h.write_u64(idx as u64);
        }
    }
}

impl ContentAddressed for VarianceAllocation {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::transition::VarianceAllocation");
        match self {
            VarianceAllocation::Components { components } => {
                h.write_u32(0);
                components.hash_into(h);
            }
            VarianceAllocation::ExternalTable { table } => {
                h.write_u32(1);
                h.write_str(table);
            }
        }
    }
}

impl ContentAddressed for NoiseProcess {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::transition::NoiseProcess");
        match self {
            NoiseProcess::IndependentGamma {
                name,
                sigma_sq,
                // Compiler-derived ∂σ²/∂θ is not identity.
                sigma_sq_grad: _,
            } => {
                h.write_u32(0);
                h.write_str(name);
                sigma_sq.hash_into(h);
            }
            NoiseProcess::JointGamma {
                name,
                // Descriptive axis metadata (`output_axes`, `component_axis`)
                // and `source_table` provenance do not alter the mathematical
                // process once `outputs`, `sigma_sq`, and `allocation` are fixed.
                output_axes: _,
                outputs,
                component_axis: _,
                source_table: _,
                sigma_sq,
                allocation,
            } => {
                h.write_u32(1);
                h.write_str(name);
                outputs.hash_into(h);
                sigma_sq.hash_into(h);
                allocation.hash_into(h);
            }
        }
    }
}

impl ContentAddressed for DrawMethod {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::transition::DrawMethod");
        match self {
            DrawMethod::Poisson => h.write_u32(0),
            DrawMethod::Overdispersed { sigma_sq, sigma_sq_grad: _ } => {
                h.write_u32(1);
                // Only the semantic σ² expr is identity; `sigma_sq_grad`
                // (∂σ²/∂θ) is compiler-derived and not hashed.
                sigma_sq.hash_into(h);
            }
            DrawMethod::Deterministic => h.write_u32(2),
            DrawMethod::SharedOverdispersed { driver } => {
                h.write_u32(3);
                h.write_str(driver);
            }
        }
    }
}

impl ContentAddressed for TransitionLineage {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let TransitionLineage { is_lineage_event, parent_pool_weights } = self;
        header(h, "ir::transition::TransitionLineage");
        is_lineage_event.hash_into(h);
        parent_pool_weights.hash_into(h);
    }
}

impl ContentAddressed for Transition {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let Transition {
            name, stoichiometry, rate, metadata, draw_method,
            rate_grad: _, rate_state_grad: _, lineage,
        } = self;
        header(h, "ir::transition::Transition");
        h.write_str(name);
        stoichiometry.hash_into(h);
        rate.hash_into(h);
        metadata.hash_into(h);
        draw_method.hash_into(h);
        // rate_grad (∂rate/∂θ) and rate_state_grad (∂rate/∂compartment, `J_x`)
        // are compiler-derived autodiff of `rate` over the already-hashed
        // params/compartments/forcings, so they are not hashed: the model hash
        // does not depend on which gradients a compile emitted.
        lineage.hash_into(h);
    }
}

// ── parameter.rs ─────────────────────────────────────────────────────────────

impl ContentAddressed for PriorDist {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::parameter::PriorDist");
        // The single-field prior structs are inlined (1:1 with variants), each
        // destructured exhaustively so a new field is a compile error here.
        match self {
            PriorDist::Uniform(UniformPrior { lower, upper }) => {
                h.write_u32(0);
                h.write_f64_bits(*lower);
                h.write_f64_bits(*upper);
            }
            PriorDist::Normal(NormalPrior { mean, sd }) => {
                h.write_u32(1);
                h.write_f64_bits(*mean);
                h.write_f64_bits(*sd);
            }
            PriorDist::LogNormal(LogNormalPrior { mu, sigma }) => {
                h.write_u32(2);
                h.write_f64_bits(*mu);
                h.write_f64_bits(*sigma);
            }
            PriorDist::HalfNormal(HalfNormalPrior { sigma }) => {
                h.write_u32(3);
                h.write_f64_bits(*sigma);
            }
            PriorDist::Beta(BetaPrior { alpha, beta }) => {
                h.write_u32(4);
                h.write_f64_bits(*alpha);
                h.write_f64_bits(*beta);
            }
            PriorDist::Gamma(GammaPrior { shape, rate }) => {
                h.write_u32(5);
                h.write_f64_bits(*shape);
                h.write_f64_bits(*rate);
            }
            PriorDist::Exponential(ExponentialPrior { rate }) => {
                h.write_u32(6);
                h.write_f64_bits(*rate);
            }
            PriorDist::Fixed(v) => {
                h.write_u32(7);
                h.write_f64_bits(*v);
            }
            // New variants take fresh discriminants (8, 9) so existing priors'
            // content hashes are unchanged.
            PriorDist::LogUniform(LogUniformPrior { lower, upper }) => {
                h.write_u32(8);
                h.write_f64_bits(*lower);
                h.write_f64_bits(*upper);
            }
            PriorDist::TruncatedNormal(TruncatedNormalPrior { mean, sd, lower, upper }) => {
                h.write_u32(9);
                h.write_f64_bits(*mean);
                h.write_f64_bits(*sd);
                h.write_f64_bits(*lower);
                h.write_f64_bits(*upper);
            }
        }
    }
}

impl ContentAddressed for HierarchicalKind {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::parameter::HierarchicalKind");
        let idx: u32 = match self {
            HierarchicalKind::Uniform => 0,
            HierarchicalKind::Normal => 1,
            HierarchicalKind::LogNormal => 2,
            HierarchicalKind::HalfNormal => 3,
            HierarchicalKind::Beta => 4,
            HierarchicalKind::Gamma => 5,
            HierarchicalKind::Exponential => 6,
        };
        h.write_u32(idx);
    }
}

impl ContentAddressed for HierarchicalPrior {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let HierarchicalPrior { kind, args, pool_over } = self;
        header(h, "ir::parameter::HierarchicalPrior");
        kind.hash_into(h);
        // args: BTreeMap<String, Expr> — sorted by key (already, but the
        // helper sorts regardless).
        h.write_str_map(args.iter());
        h.write_str(pool_over);
    }
}

impl ContentAddressed for ParamKind {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::parameter::ParamKind");
        // Permanent variant indices (run-id stability) — new kinds append.
        let idx: u32 = match self {
            ParamKind::Rate        => 0,
            ParamKind::Probability => 1,
            ParamKind::Count       => 2,
            ParamKind::Positive    => 3,
            ParamKind::Real        => 4,
            ParamKind::Instant     => 5,
            ParamKind::Duration    => 6,
        };
        h.write_u32(idx);
    }
}

impl ContentAddressed for PriorSpec {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::parameter::PriorSpec");
        // Permanent variant indices (run-id stability).
        match self {
            PriorSpec::Flat => h.write_u32(0),
            PriorSpec::Dist(d) => {
                h.write_u32(1);
                d.hash_into(h);
            }
            PriorSpec::Hierarchical(hp) => {
                h.write_u32(2);
                hp.hash_into(h);
            }
        }
    }
}

impl ContentAddressed for ParamValue {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::parameter::ParamValue");
        // Permanent variant indices (run-id stability).
        match self {
            ParamValue::Fixed { value } => {
                h.write_u32(0);
                h.write_f64_bits(*value);
            }
            ParamValue::Estimated { init, bounds, prior } => {
                h.write_u32(1);
                hash_opt_f64(h, init);
                // bounds: Option<(f64, f64)> — structural floats, inlined.
                match bounds {
                    None => h.write_u8(0),
                    Some((lo, hi)) => {
                        h.write_u8(1);
                        h.write_f64_bits(*lo);
                        h.write_f64_bits(*hi);
                    }
                }
                prior.hash_into(h);
            }
            ParamValue::Required => h.write_u32(2),
        }
    }
}

impl ContentAddressed for Constant {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let Constant { name, value, kind } = self;
        header(h, "ir::parameter::Constant");
        h.write_str(name);
        // Structural float: raw bits, ±0.0/NaN-distinct.
        h.write_f64_bits(*value);
        kind.hash_into(h);
    }
}

impl ContentAddressed for Parameter {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let Parameter { name, value, param_kind, param_dim } = self;
        header(h, "ir::parameter::Parameter");
        h.write_str(name);
        value.hash_into(h);
        param_kind.hash_into(h);
        param_dim.hash_into(h);
    }
}

// ── observation.rs ───────────────────────────────────────────────────────────

impl ContentAddressed for ObsFlowBinding {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        let ObsFlowBinding { name, flows } = self;
        header(h, "ir::observation::ObsFlowBinding");
        h.write_str(name);
        flows.hash_into(h);
    }
}

impl ContentAddressed for Projection {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::observation::Projection");
        // Each variant's index is permanent. A new variant takes the next
        // unused index and is appended at the end; renumbering an existing one
        // changes the hash of every model that uses the shifted variant.
        match self {
            Projection::CumulativeFlow(s) => {
                h.write_u32(0);
                h.write_str(s);
            }
            Projection::CurrentPop(s) => {
                h.write_u32(1);
                h.write_str(s);
            }
            Projection::CurrentPopSum(v) => {
                h.write_u32(2);
                v.hash_into(h);
            }
            Projection::DerivedExpr(e) => {
                h.write_u32(3);
                e.hash_into(h);
            }
            Projection::CumulativeFlowSum(v) => {
                h.write_u32(4);
                v.hash_into(h);
            }
            // Numerator, then denominator.
            Projection::FlowRatio { numerator, denominator } => {
                h.write_u32(5);
                numerator.hash_into(h);
                denominator.hash_into(h);
            }
            // Stream-local accumulated flow bindings, then optional projected expr.
            Projection::FlowBindings { bindings, projected } => {
                h.write_u32(6);
                bindings.hash_into(h);
                projected.hash_into(h);
            }
        }
    }
}

impl ContentAddressed for Likelihood {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::observation::Likelihood");
        // Variant index (declaration order — permanent, new variants append).
        h.write_u32(match self {
            Likelihood::Poisson(_) => 0,
            Likelihood::NegBinomial(_) => 1,
            Likelihood::Normal(_) => 2,
            Likelihood::Binomial(_) => 3,
            Likelihood::BetaBinomial(_) => 4,
            Likelihood::Bernoulli(_) => 5,
            Likelihood::ZeroInflatedNegBinomial(_) => 6,
            // Not in declaration order: a new index must not renumber an
            // existing variant, which would re-key every model using it.
            // Beta's mean/concentration are both `Diffable`, so the derived
            // `diffables()` traversal below hashes them; nothing to add to the
            // explicit-`n` match.
            Likelihood::Beta(_) => 7,
        });
        // The θ-independent `n` (Binomial/BetaBinomial) carries no gradient, so
        // it is not a `Diffable` and must be hashed explicitly, before the
        // differentiable positions. It is the only such argument left.
        //
        // Exhaustive, no `_` arm. A wildcard here would let a new
        // family whose argument is a bare `Expr` go silently un-hashed, and two
        // models differing only in that argument would share a hash. `n` is
        // the standing proof that the hazard is real rather than hypothetical.
        // Adding a variant is a compile error here.
        //
        // Each family struct is destructured exhaustively too. A `Diffable`
        // field is bound `_` because the derived `diffables()` traversal below
        // hashes it; a new `#[differentiate(skip)]` field (the only kind that
        // traversal cannot see) is then a compile error here until it is
        // hashed explicitly like `n`.
        match self {
            Likelihood::Binomial(BinomialLikelihood { n, p: _ }) => n.hash_into(h),
            Likelihood::BetaBinomial(BetaBinomialLikelihood { n, alpha: _, beta: _ }) => {
                n.hash_into(h)
            }
            // Every argument is a `Diffable`; the derived traversal below hashes
            // them all, so there is nothing to add here.
            Likelihood::Poisson(PoissonLikelihood { rate: _ })
            | Likelihood::NegBinomial(NegBinomialLikelihood { mean: _, dispersion: _ })
            | Likelihood::Normal(NormalLikelihood { mean: _, sd: _ })
            | Likelihood::Beta(BetaLikelihood { mean: _, concentration: _ })
            | Likelihood::Bernoulli(BernoulliLikelihood { p: _ })
            | Likelihood::ZeroInflatedNegBinomial(ZeroInflatedNegBinomialLikelihood {
                mean: _,
                dispersion: _,
                pi: _,
            }) => {}
        }
        // Every differentiable position (each `Diffable` = expr + classified grad
        // map), in declaration order, via the derived traversal — so a new
        // likelihood argument is hashed automatically, never forgotten.
        for (_, d) in self.diffables() {
            d.hash_into(h);
        }
    }
}

impl ContentAddressed for RegularSchedule {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let RegularSchedule { start, step, end } = self;
        header(h, "ir::observation::RegularSchedule");
        h.write_f64_bits(*start);
        h.write_f64_bits(*step);
        h.write_f64_bits(*end);
    }
}

impl ContentAddressed for ObservationSchedule {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::observation::ObservationSchedule");
        match self {
            ObservationSchedule::AtTimes(times) => {
                h.write_u32(0);
                h.write_f64_slice(times);
            }
            ObservationSchedule::Regular(r) => {
                h.write_u32(1);
                r.hash_into(h);
            }
        }
    }
}

impl ContentAddressed for ColumnRole {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::observation::ColumnRole");
        // Permanent variant indices (run-id stability) — new roles append.
        match self {
            ColumnRole::Time => h.write_u32(0),
            ColumnRole::Dim(d) => {
                h.write_u32(1);
                h.write_str(d);
            }
            ColumnRole::Value(k) => {
                h.write_u32(2);
                k.hash_into(h);
            }
            ColumnRole::WindowStart => h.write_u32(3),
            ColumnRole::WindowStop => h.write_u32(4),
        }
    }
}

impl ContentAddressed for Covers {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::observation::Covers");
        // Permanent variant indices (run-id stability) — new forms append.
        match self {
            Covers::From { offset, span } => {
                h.write_u32(0);
                h.write_f64_bits(*offset);
                h.write_f64_bits(*span);
            }
            Covers::Until { offset, span } => {
                h.write_u32(1);
                h.write_f64_bits(*offset);
                h.write_f64_bits(*span);
            }
            Covers::WindowColumns => h.write_u32(2),
        }
    }
}

impl ContentAddressed for ObsColumn {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let ObsColumn { name, role } = self;
        header(h, "ir::observation::ObsColumn");
        h.write_str(name);
        role.hash_into(h);
    }
}

impl ContentAddressed for StratumKey {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let StratumKey { dim, level } = self;
        header(h, "ir::observation::StratumKey");
        h.write_str(dim);
        h.write_str(level);
    }
}

impl ContentAddressed for ObservationModel {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let ObservationModel {
            name, source, columns, scored, emit_schedule, stratum, covers, projection,
            projection_state_grad: _, projection_flow_grad: _, likelihood,
        } = self;
        header(h, "ir::observation::ObservationModel");
        h.write_str(name);
        h.write_str(source);
        columns.hash_into(h);
        h.write_str(scored);
        emit_schedule.hash_into(h);
        // `stratum` routes file rows to this leaf and `covers` changes what
        // the likelihood scores, so both are identity — hashed as values,
        // empty and absent included.
        stratum.hash_into(h);
        covers.hash_into(h);
        projection.hash_into(h);
        // projection_state_grad (∂projection/∂compartment) is the
        // compiler-derived WrtPop gradient of a DerivedExpr projection —
        // autodiff of `projection` — so it is not hashed.
        likelihood.hash_into(h);
    }
}

// ── ode_equation.rs ──────────────────────────────────────────────────────────

impl ContentAddressed for OdeEquation {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let OdeEquation { compartment, derivative } = self;
        header(h, "ir::ode_equation::OdeEquation");
        h.write_str(compartment);
        derivative.hash_into(h);
    }
}

// ── table.rs ─────────────────────────────────────────────────────────────────

impl ContentAddressed for OobPolicy {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::table::OobPolicy");
        // Error keeps index 2; indices 0 and 1 are unused. Renumbering would
        // change the hash of every model with an `Error` table.
        let idx: u32 = match self {
            OobPolicy::Error => 2,
        };
        h.write_u32(idx);
    }
}

impl ContentAddressed for TableAxis {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        let TableAxis { label, dim, levels } = self;
        header(h, "ir::table::TableAxis");
        h.write_str(label);
        h.write_str(dim);
        h.write_len(levels.len() as u64);
        for lv in levels {
            h.write_str(lv);
        }
    }
}

impl ContentAddressed for CellCount {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::table::CellCount");
        let idx: u32 = match self {
            CellCount::One  => 0,
            CellCount::Many => 1,
        };
        h.write_u32(idx);
    }
}

impl ContentAddressed for TableDefault {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::table::TableDefault");
        match self {
            TableDefault::Value(v) => {
                h.write_u32(0);
                h.write_f64_bits(*v);
            }
            TableDefault::EmptyList => {
                h.write_u32(1);
            }
        }
    }
}

impl ContentAddressed for ExternalTable {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        let ExternalTable { external, cell, default, scale, ignore, declared_dimensions } = self;
        header(h, "ir::table::ExternalTable");
        h.write_str(external);
        cell.hash_into(h);
        default.hash_into(h);
        h.write_f64_bits(*scale);
        h.write_len(ignore.len() as u64);
        for col in ignore {
            h.write_str(col);
        }
        h.write_len(declared_dimensions.len() as u64);
        for dim in declared_dimensions {
            h.write_str(dim);
        }
    }
}

impl ContentAddressed for TableValues {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::table::TableValues");
        match self {
            TableValues::Scalars(values) => {
                h.write_u32(0);
                values.hash_into(h);
            }
            TableValues::Lists { offsets, values } => {
                h.write_u32(1);
                h.write_len(offsets.len() as u64);
                for &o in offsets {
                    h.write_u64(o as u64);
                }
                values.hash_into(h);
            }
            TableValues::External(ext) => {
                h.write_u32(2);
                ext.hash_into(h);
            }
        }
    }
}

impl ContentAddressed for Table {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let Table { name, axes, kind, values, out_of_bounds } = self;
        header(h, "ir::table::Table");
        h.write_str(name);
        axes.hash_into(h);
        kind.hash_into(h);
        values.hash_into(h);
        out_of_bounds.hash_into(h);
    }
}

// ── time_func.rs ─────────────────────────────────────────────────────────────

impl ContentAddressed for TimeFuncKind {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::time_func::TimeFuncKind");
        match self {
            // Each kind's struct is destructured exhaustively, so a new field is
            // a compile error here rather than a silently unhashed one.
            TimeFuncKind::Sinusoidal(Sinusoidal { amplitude, period, phase, baseline }) => {
                h.write_u32(0);
                amplitude.hash_into(h);
                period.hash_into(h);
                phase.hash_into(h);
                baseline.hash_into(h);
            }
            TimeFuncKind::Piecewise(Piecewise { breakpoints, values }) => {
                h.write_u32(1);
                breakpoints.hash_into(h);
                values.hash_into(h);
            }
            TimeFuncKind::Interpolated(Interpolated { source, method }) => {
                // InterpMethod inlined.
                let m: u32 = match method {
                    InterpMethod::Linear => 0,
                    InterpMethod::Constant => 1,
                    InterpMethod::Spline => 2,
                };
                match source {
                    // Knots keep the stream they always had, under tag 2.
                    InterpSource::Knots { times, values } => {
                        h.write_u32(2);
                        times.hash_into(h);
                        values.hash_into(h);
                    }
                    // An external forcing hashes its declaration — which file
                    // name, which rows, which columns, the unit scale — never
                    // the file: the bound file's bytes are an input of the run
                    // that binds it, so one model serves every binding.
                    // Tag 7: no other forcing kind uses it.
                    InterpSource::External(ExternalSeries {
                        external, time_col, value_col, key, value_scale,
                    }) => {
                        h.write_u32(7);
                        h.write_str(external);
                        h.write_str(time_col);
                        h.write_str(value_col);
                        match key {
                            None => h.write_u32(0),
                            Some(SeriesKey { column, level }) => {
                                h.write_u32(1);
                                h.write_str(column);
                                h.write_str(level);
                            }
                        }
                        h.write_f64_bits(*value_scale);
                    }
                }
                h.write_u32(m);
            }
            TimeFuncKind::Periodic(Periodic { period, values }) => {
                h.write_u32(3);
                period.hash_into(h);
                values.hash_into(h);
            }
            TimeFuncKind::Fourier(Fourier { period, harmonics }) => {
                h.write_u32(4);
                period.hash_into(h);
                // harmonics: Vec<(Expr, Expr)>.
                harmonics.hash_into(h);
            }
            TimeFuncKind::PeriodicSpline(PeriodicSpline { period, n_basis, degree, coefs, link }) => {
                h.write_u32(5);
                period.hash_into(h);
                n_basis.hash_into(h);
                degree.hash_into(h);
                coefs.hash_into(h);
                hash_spline_link(*link, h);
            }
            TimeFuncKind::BSpline(BSpline { knots, degree, coefs, link }) => {
                h.write_u32(6);
                match knots {
                    BSplineKnots::Uniform { lower, upper, n_intervals } => {
                        h.write_u32(0);
                        lower.hash_into(h);
                        upper.hash_into(h);
                        n_intervals.hash_into(h);
                    }
                    BSplineKnots::Explicit { breakpoints } => {
                        h.write_u32(1);
                        breakpoints.hash_into(h);
                    }
                }
                degree.hash_into(h);
                match coefs {
                    SplineCoefs::Explicit { coefs } => {
                        h.write_u32(0);
                        coefs.hash_into(h);
                    }
                    SplineCoefs::Smooth { level, slope, scale, modes, per } => {
                        h.write_u32(1);
                        level.hash_into(h);
                        slope.hash_into(h);
                        scale.hash_into(h);
                        modes.hash_into(h);
                        per.hash_into(h);
                    }
                }
                hash_spline_link(*link, h);
            }
        }
    }
}

/// A spline's `link`. Matched
/// exhaustively, so a new link is a compile error here.
fn hash_spline_link(link: SplineLink, h: &mut CanonicalHasher) {
    h.write_u32(match link {
        SplineLink::Identity => 0,
        SplineLink::Log => 1,
    });
}

impl ContentAddressed for TimeFunction {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let TimeFunction { name, kind, dim, lag, data_source: _ } = self;
        header(h, "ir::time_func::TimeFunction");
        h.write_str(name);
        kind.hash_into(h);
        dim.hash_into(h);
        // Lag is identity — two models that differ only by a forcing's
        // evaluation-time shift produce different trajectories and must re-key.
        // The Option impl tags presence, so `None` (no lag) stays distinct from
        // any `Some(lag)`.
        lag.hash_into(h);
        // `data_source` is not folded. It is the
        // compile-time provenance of a `data = "path"` forcing — the path as
        // written plus the SHA-256 of the file's bytes — and neither can change
        // a trajectory, because `kind` already carries the knots that were read
        // out of that file and is hashed, two lines up.
        //
        // The content hash is therefore redundant with what is already hashed:
        // a file edit that moves a compiled value re-keys through the value.
        // Folding the byte hash in as well would add re-keys that no value
        // justifies — a comment line, a trailing newline, CRLF, a reordered
        // column, rows for a stratum this model does not read — invalidating
        // the cache for a model that is bit-for-bit the same model. And the
        // path must not re-key at all: the same bytes read from a copy, or from
        // a checkout at a different relative prefix, are the same model.
        //
        // Pinned by `ir_forcing_data_source_excluded_from_hash` (both fields
        // are inert) and `ir_forcing_knots_change_hash` (the file's content
        // still moves the hash, via the values) in `impls/tests.rs`. Adding the
        // field here would make a moved or re-saved data file a different
        // model.
    }
}

// ── intervention.rs ──────────────────────────────────────────────────────────

impl ContentAddressed for RecurringSchedule {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let RecurringSchedule { start, period, end, at_day } = self;
        header(h, "ir::intervention::RecurringSchedule");
        h.write_f64_bits(*start);
        h.write_f64_bits(*period);
        h.write_f64_bits(*end);
        hash_opt_f64(h, at_day);
    }
}

impl ContentAddressed for ScheduleEntry {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::intervention::ScheduleEntry");
        match self {
            ScheduleEntry::Time(expr) => {
                h.write_u32(0);
                expr.hash_into(h);
            }
            ScheduleEntry::List { table, cell } => {
                h.write_u32(1);
                h.write_str(table);
                h.write_u64(*cell as u64);
            }
        }
    }
}

impl ContentAddressed for InterventionSchedule {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::intervention::InterventionSchedule");
        match self {
            InterventionSchedule::AtTimes(times) => {
                h.write_u32(0);
                h.write_f64_slice(times);
            }
            InterventionSchedule::AtTimesExpr(exprs) => {
                h.write_u32(1);
                exprs.hash_into(h);
            }
            InterventionSchedule::Recurring(r) => {
                h.write_u32(2);
                r.hash_into(h);
            }
            InterventionSchedule::AtUnbound(entries) => {
                h.write_u32(3);
                entries.hash_into(h);
            }
        }
    }
}


impl ContentAddressed for CmpOp {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::intervention::CmpOp");
        // Permanent variant indices (run-id stability) — new ops append.
        let idx: u32 = match self {
            CmpOp::Lt => 0,
            CmpOp::Le => 1,
            CmpOp::Gt => 2,
            CmpOp::Ge => 3,
            CmpOp::Eq => 4,
            CmpOp::Neq => 5,
        };
        h.write_u32(idx);
    }
}

impl ContentAddressed for ObsReducer {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::intervention::ObsReducer");
        // Permanent variant indices (run-id stability) — new reducers append.
        let idx: u32 = match self {
            ObsReducer::Latest => 0,
            ObsReducer::Sum => 1,
            ObsReducer::Mean => 2,
            ObsReducer::Max => 3,
        };
        h.write_u32(idx);
    }
}

impl ContentAddressed for TriggerQuantity {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::intervention::TriggerQuantity");
        match self {
            TriggerQuantity::Observed { stream, window, reducer } => {
                h.write_u32(0);
                h.write_str(stream);
                hash_opt_f64(h, window);
                reducer.hash_into(h);
            }
        }
    }
}

impl ContentAddressed for TriggerThreshold {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::intervention::TriggerThreshold");
        match self {
            TriggerThreshold::Const(v) => {
                h.write_u32(0);
                h.write_f64_bits(*v);
            }
            TriggerThreshold::Param(name) => {
                h.write_u32(1);
                h.write_str(name);
            }
        }
    }
}

impl ContentAddressed for TriggerExpr {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::intervention::TriggerExpr");
        match self {
            TriggerExpr::Cmp { lhs, op, rhs } => {
                h.write_u32(0);
                lhs.hash_into(h);
                op.hash_into(h);
                rhs.hash_into(h);
            }
            TriggerExpr::And(a, b) => {
                h.write_u32(1);
                a.hash_into(h);
                b.hash_into(h);
            }
            TriggerExpr::Or(a, b) => {
                h.write_u32(2);
                a.hash_into(h);
                b.hash_into(h);
            }
            TriggerExpr::Not(a) => {
                h.write_u32(3);
                a.hash_into(h);
            }
        }
    }
}

impl ContentAddressed for ReactiveTrigger {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let ReactiveTrigger { when_, after, once, cooldown } = self;
        header(h, "ir::intervention::ReactiveTrigger");
        when_.hash_into(h);
        h.write_f64_bits(*after);
        once.hash_into(h);
        hash_opt_f64(h, cooldown);
    }
}

impl ContentAddressed for FireSource {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::intervention::FireSource");
        match self {
            FireSource::Scheduled(s) => {
                h.write_u32(0);
                s.hash_into(h);
            }
            FireSource::Reactive(t) => {
                h.write_u32(1);
                t.hash_into(h);
            }
        }
    }
}

impl ContentAddressed for Action {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::intervention::Action");
        // Each action struct is destructured exhaustively, so a new field is a
        // compile error here rather than a silently unhashed one.
        // The `*_grad` maps (∂amount/∂θ) are compiler-derived autodiff of the
        // amount expression over the already-hashed params, so model identity
        // leaves them out, exactly as for a transition's `rate_grad`.
        match self {
            Action::FractionTransfer(FractionTransfer { src, dst, fraction, fraction_grad: _ }) => {
                h.write_u32(0);
                h.write_str(src);
                match dst {
                    Some(d) => h.write_str(d),
                    None => h.write_u64(u64::MAX),
                }
                fraction.hash_into(h);
            }
            Action::AbsoluteTransfer(AbsoluteTransfer { src, dst, count }) => {
                h.write_u32(1);
                h.write_str(src);
                match dst {
                    Some(d) => h.write_str(d),
                    None => h.write_u64(u64::MAX),
                }
                count.hash_into(h);
            }
            Action::GroupedTransfer(GroupedTransfer { pairs, amount }) => {
                h.write_u32(4);
                h.write_len(pairs.len() as u64);
                for (src, dst) in pairs {
                    h.write_str(src);
                    match dst {
                        Some(d) => h.write_str(d),
                        None => h.write_u64(u64::MAX),
                    }
                }
                match amount {
                    GroupedAmount::Fraction { fraction, fraction_grad: _ } => {
                        h.write_u32(0);
                        fraction.hash_into(h);
                    }
                    GroupedAmount::Count { count } => {
                        h.write_u32(1);
                        count.hash_into(h);
                    }
                }
            }
            Action::Set(SetAction { compartment, value, value_grad: _ }) => {
                h.write_u32(2);
                h.write_str(compartment);
                value.hash_into(h);
            }
            Action::Add(AddAction { compartment, count, count_grad: _ }) => {
                h.write_u32(3);
                h.write_str(compartment);
                count.hash_into(h);
            }
        }
    }
}

impl ContentAddressed for Intervention {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        // `schedule_sources` is provenance metadata (which external table names
        // contributed to this schedule), analogous to `TimeFunction::data_source`;
        // the unbound declaration (`AtUnbound`) or bound fire times (`AtTimes`)
        // already enter the hash via `fire`.
        let Intervention { name, base_name, fire, actions, kind, schedule_sources: _ } = self;
        header(h, "ir::intervention::Intervention");
        h.write_str(name);
        base_name.hash_into(h);
        fire.hash_into(h);
        actions.hash_into(h);
        kind.hash_into(h);
    }
}

impl ContentAddressed for InterventionKind {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::intervention::InterventionKind");
        // Permanent variant indices (run-id stability) — new kinds append.
        let idx: u32 = match self {
            InterventionKind::Scenario => 0,
            InterventionKind::Event    => 1,
        };
        h.write_u32(idx);
    }
}

// ── model.rs ─────────────────────────────────────────────────────────────────

impl ContentAddressed for CompartmentKind {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::model::CompartmentKind");
        let idx: u32 = match self {
            CompartmentKind::Integer => 0,
            CompartmentKind::Real => 1,
        };
        h.write_u32(idx);
    }
}

impl ContentAddressed for Compartment {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let Compartment { name, kind } = self;
        header(h, "ir::model::Compartment");
        h.write_str(name);
        kind.hash_into(h);
    }
}

impl ContentAddressed for DerivedCompartment {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        let DerivedCompartment { name, expr } = self;
        header(h, "ir::model::DerivedCompartment");
        h.write_str(name);
        expr.hash_into(h);
    }
}

impl ContentAddressed for InitCountLaw {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::model::InitCountLaw");
        // Variant index (declaration order — permanent, new variants append).
        h.write_u32(match self {
            InitCountLaw::Poisson(_) => 0,
            InitCountLaw::Binomial(_) => 1,
            InitCountLaw::NegBinomial(_) => 2,
        });
        // The θ-independent `n` (Binomial) carries no gradient, so it is not a
        // `Diffable` and the derived traversal below cannot see it — hash it
        // explicitly, or two models differing only in their number of trials
        // would share a hash. Exhaustive (no `_` arm) so a new law whose
        // argument is a bare `Expr` is a compile error here, not a silent
        // omission.
        // The family structs are destructured exhaustively as in `Likelihood`:
        // `Diffable` fields are `_` (hashed by the traversal below), so a new
        // non-`Diffable` field is a compile error here.
        match self {
            InitCountLaw::Binomial(BinomialLikelihood { n, p: _ }) => n.hash_into(h),
            InitCountLaw::Poisson(PoissonLikelihood { rate: _ })
            | InitCountLaw::NegBinomial(NegBinomialLikelihood { mean: _, dispersion: _ }) => {}
        }
        // Every differentiable position, in declaration order, via the derived
        // traversal — a new argument is hashed automatically.
        for (_, d) in self.diffables() {
            d.hash_into(h);
        }
    }
}

impl ContentAddressed for InitRealLaw {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::model::InitRealLaw");
        h.write_u32(match self {
            InitRealLaw::Normal(_) => 0,
        });
        // No bare-`Expr` argument in any variant; exhaustive so adding one is a
        // compile error.
        match self {
            InitRealLaw::Normal(NormalLikelihood { mean: _, sd: _ }) => {}
        }
        for (_, d) in self.diffables() {
            d.hash_into(h);
        }
    }
}

impl ContentAddressed for InitSpec {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::model::InitSpec");
        match self {
            InitSpec::Deterministic(e) => {
                h.write_u32(0);
                e.hash_into(h);
            }
            InitSpec::Count(law) => {
                h.write_u32(1);
                law.hash_into(h);
            }
            InitSpec::Real(law) => {
                h.write_u32(2);
                law.hash_into(h);
            }
        }
    }
}

impl ContentAddressed for InitialConditions {
    /// Hashed **in declaration order**, unlike the sorted `write_str_map`
    /// helpers. `InitialConditions` is an ordered container (`IndexMap`) and the
    /// order is part of the model's identity, so sorting here would hash two
    /// different models to the same key. Over-keying is the safe direction: a
    /// reordered init block re-keys its runs, it never reuses another model's.
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::model::InitialConditions");
        let InitialConditions(entries) = self;
        h.write_len(entries.len() as u64);
        for (k, v) in entries.iter() {
            h.write_str(k);
            v.hash_into(h);
        }
    }
}

impl ContentAddressed for RegularOutputSchedule {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let RegularOutputSchedule { start, step } = self;
        header(h, "ir::model::RegularOutputSchedule");
        h.write_f64_bits(*start);
        h.write_f64_bits(*step);
    }
}

impl ContentAddressed for OutputSchedule {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        header(h, "ir::model::OutputSchedule");
        match self {
            OutputSchedule::Regular(r) => {
                h.write_u32(0);
                r.hash_into(h);
            }
            OutputSchedule::AtTimes(times) => {
                h.write_u32(1);
                h.write_f64_slice(times);
            }
        }
    }
}

impl ContentAddressed for OutputConfig {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let OutputConfig { times, trajectory, observations } = self;
        header(h, "ir::model::OutputConfig");
        times.hash_into(h);
        trajectory.hash_into(h);
        observations.hash_into(h);
    }
}

impl ContentAddressed for SimulationConfig {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let SimulationConfig {
            t_start, t_end, dt, rng_seed, integrator, t_end_anchor,
            t_start_anchor,
        } = self;
        header(h, "ir::model::SimulationConfig");
        h.write_f64_bits(*t_start);
        h.write_f64_bits(*t_end);
        hash_opt_f64(h, dt);
        rng_seed.hash_into(h);
        // The integrator changes the trajectory, so it is identity — its
        // variant and tolerances, always, the default included.
        hash_integrator(h, integrator);
        // An anchored horizon is identity. The sim path resolves and
        // clears it before the model is hashed, so what it guards is the
        // paths that hash an as-compiled model (fit sidecar, model-level
        // provenance).
        hash_anchor_opt(h, t_end_anchor);
        // An anchored start is identity on the same terms as the horizon: two
        // anchors bake the same NaN start, so only this field tells them
        // apart on the paths that hash an as-compiled model.
        hash_anchor_opt(h, t_start_anchor);
    }
}

/// Hash the ODE integrator choice: a variant tag, then (for `Rk45`) each
/// tolerance as an `Option` — so `Rk4`, `Rk45` at runtime defaults, and each
/// explicit tolerance hash distinctly and none of them hashes as nothing.
fn hash_integrator(h: &mut CanonicalHasher, i: &crate::model::Integrator) {
    match i {
        crate::model::Integrator::Rk4 => h.write_u8(0),
        crate::model::Integrator::Rk45 { atol, rtol } => {
            h.write_u8(1);
            hash_opt_f64(h, atol);
            hash_opt_f64(h, rtol);
        }
    }
}

/// Hash an optional observation anchor: a presence byte, then the anchor and
/// its offset.
fn hash_anchor_opt(h: &mut CanonicalHasher, a: &Option<AnchoredTime>) {
    match a {
        None => h.write_u8(0),
        Some(AnchoredTime { anchor, offset }) => {
            h.write_u8(1);
            h.write_str(anchor.as_str());
            h.write_f64_bits(*offset);
        }
    }
}

impl ContentAddressed for Preset {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let Preset {
            name, label, params, enable, disable, scale, compose, t_end, t_end_anchor,
        } = self;
        header(h, "ir::model::Preset");
        h.write_str(name);
        h.write_str(label);
        h.write_str_f64_map(params.iter());
        enable.hash_into(h);
        disable.hash_into(h);
        h.write_str_f64_map(scale.iter());
        compose.hash_into(h);
        hash_opt_f64(h, t_end);
        hash_anchor_opt(h, t_end_anchor);
    }
}

impl ContentAddressed for Dimension {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let Dimension { name, values } = self;
        header(h, "ir::model::Dimension");
        h.write_str(name);
        values.hash_into(h);
    }
}

impl ContentAddressed for ModelStructure {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let ModelStructure {
            dimensions, compartment_dims, base_compartments,
            transmission_transitions, infectious_compartments,
        } = self;
        header(h, "ir::model::ModelStructure");
        dimensions.hash_into(h);
        // compartment_dims: HashMap<String, Vec<String>>.
        h.write_str_map(compartment_dims.iter());
        base_compartments.hash_into(h);
        transmission_transitions.hash_into(h);
        infectious_compartments.hash_into(h);
    }
}

impl ContentAddressed for BalanceSpec {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let BalanceSpec { target, expr } = self;
        header(h, "ir::model::BalanceSpec");
        h.write_str(target);
        expr.hash_into(h);
    }
}

impl ContentAddressed for Binding {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let Binding { name, expr } = self;
        header(h, "ir::model::Binding");
        h.write_str(name);
        expr.hash_into(h);
    }
}

impl ContentAddressed for Model {
    fn hash_into(&self, h: &mut CanonicalHasher) {
        // Digest each hoisted subtree's body, in order, each in terms
        // of the ones before it (a hoisted subtree may contain an earlier one).
        // Every reference in the fields is then hashed as the body it names.
        let mut hoisted = super::hash::HoistedBodies::new();
        for b in &self.per_eval_bindings {
            let digest = CanonicalHasher::digest_with_hoisted_bodies(&b.expr, &hoisted);
            hoisted.insert(b.name.clone(), digest);
        }
        h.with_hoisted_bodies(hoisted, |h| self.hash_fields(h));
    }
}

/// The model's hashed fields, in order; `Model::hash_into` calls it with the
/// table of hoisted bodies in force.
trait HashFields {
    fn hash_fields(&self, h: &mut CanonicalHasher);
}

impl HashFields for Model {
    fn hash_fields(&self, h: &mut CanonicalHasher) {
        // Exhaustive destructure: a new IR field must not silently escape the
        // model hash — add it below, or bind it `_` with the reason.
        let Model {
            // The model's name is the source file's stem (`camdlc` sets it from
            // the path), a label like a leaf directory's label: renaming or
            // copying the file must not re-key the model.
            name: _,
            version, time_unit, description, origin, origin_rata_die,
            compartments, derived_compartments, transitions, noise_processes, ode_equations, time_functions, tables,
            interventions, observations, parameters, constants,
            // Declared fit reparameterizations are not part of the scientific
            // model's identity: adding, removing, or editing an unselected map
            // leaves the scientific model unchanged. Selected maps enter the
            // fit method's identity in `fit_store`.
            reparameterizations: _,
            bindings,
            // Not hashed as a list; see below, at `bindings`.
            per_eval_bindings: _,
            initial_conditions, ic_grad: _, output, simulation, presets,
            model_structure, balance, identity_tracked_compartments,
            // Reporting-only reductions/contrasts, documented in `ir::model` as
            // deliberately excluded from `Model::hash_into`: a different
            // vocabulary over one model is one model.
            quantities: _, contrasts: _,
            // Each `let` lowered on its own, for `camdl eval`: the
            // simulator does not read it, so it is not the model.
            lets: _,
        } = self;
        header(h, "ir::model::Model");
        h.write_str(version);
        h.write_str(time_unit);
        description.hash_into(h);
        origin.hash_into(h);
        origin_rata_die.hash_into(h);
        compartments.hash_into(h);
        transitions.hash_into(h);
        ode_equations.hash_into(h);
        time_functions.hash_into(h);
        tables.hash_into(h);
        interventions.hash_into(h);
        observations.hash_into(h);
        parameters.hash_into(h);
        // A constant's value is identity (a different constant is a different
        // model). Hashed unconditionally: an empty list writes its length
        // prefix.
        constants.hash_into(h);
        bindings.hash_into(h);
        // `per_eval_bindings` (the subtrees hoisted by loop-invariant code
        // motion) is not hashed as a list. A subtree that a hashed expression
        // refers to enters through that reference, as its body's digest; one
        // that only a gradient map refers to is, like the gradient maps, not
        // identity.
        initial_conditions.hash_into(h);
        // ic_grad (∂(initial_state)/∂θ, the forward-sensitivity seed) is
        // compiler-derived autodiff of the parameterized initial conditions over
        // the already-hashed params, so it is not hashed.
        output.hash_into(h);
        simulation.hash_into(h);
        presets.hash_into(h);
        model_structure.hash_into(h);
        balance.hash_into(h);
        identity_tracked_compartments.hash_into(h);
        // Environmental noise processes are model identity, hashed only when
        // present with a domain-separated tag after the fixed fields so models
        // without `noise {}` keep their exact `model_ir_hash` and never re-key
        // stored fits.
        if !noise_processes.is_empty() {
            h.write_type_tag("ir::model::Model::noise_processes");
            noise_processes.hash_into(h);
        }
        // Derived compartments are model identity, hashed only when present
        // with a domain-separated tag after the fixed fields so models without
        // derived compartments keep their exact `model_ir_hash`.
        if !derived_compartments.is_empty() {
            h.write_type_tag("ir::model::Model::derived_compartments");
            derived_compartments.hash_into(h);
        }
    }
}

#[cfg(test)]
mod tests;
