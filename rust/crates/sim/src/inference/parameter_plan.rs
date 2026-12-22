//! The correspondence between the vector a sampler moves in and the model's
//! parameters.
//!
//! A sampler proposes in an unconstrained real vector `z`, one entry per
//! *active variable*. The model is evaluated at its own parameter vector,
//! which also holds the fixed values. A [`ParameterPlan`] owns the map
//! between the two:
//!
//!   z  --C-->  q  --R-->  theta (free)  --kappa-->  m (full model)
//!
//! - [`ParameterPlan::encode`] takes a model point to `z`.
//! - [`ParameterPlan::decode_checked`] takes `z` to a model point, enforcing
//!   target boxes (returning [`DecodeOutcome::OutOfBox`] for exact rejection)
//!   and returning the scalar and joint log determinants.
//! - [`ParameterPlan::prior_points_at`] produces the [`PriorPoint`] vector in
//!   free-parameter order (using exact `z`-based logarithms for scalar blocks
//!   and canonical model values for joint-mapped targets).
//! - [`ParameterPlan::pullback`] pulls a model-scale gradient `grad_theta`
//!   back to `grad_z`, optionally including both the joint determinant
//!   gradient `r_j = tr(J^{-1} dJ/dq_j)` and the scalar constraint determinant
//!   gradient for Bayesian gradient samplers.
//!
//! Three distinct slot types — [`ActiveSlot`], [`FreeSlot`], and [`ModelSlot`]
//! — prevent indexing one space with another, including when a joint block
//! covers nonadjacent targets.

use std::collections::{HashMap, HashSet};

use ir::parameter::ParamKind;

use super::prior::PriorPoint;
use super::reparam::{lu_factor, CompiledJointMap};
use super::types::{EstimatedParam, Transform};

/// The position of a parameter in the full model vector, fixed values
/// included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelSlot(pub usize);

/// The position of an active variable in `z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveSlot(pub usize);

/// The position of a free parameter in the fit's `EstimatedParam` / `Prior`
/// slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreeSlot(pub usize);

/// One entry of `z`: its name in reports and saved states (qualified as
/// `map.coord` for joint-block coordinates, or bare parameter name for
/// untouched scalars), and the scalar map from `z` onto its domain.
#[derive(Clone, Debug)]
pub struct ActiveVariable {
    pub name: String,
    pub transform: Transform,
    /// `Some((map_name, coord_name))` for a coordinate of a joint block;
    /// `None` for an untouched scalar parameter.
    pub joint_coord: Option<(String, String)>,
}

/// How one group of active variables determines one group of model
/// parameters.
#[derive(Clone, Debug)]
enum BlockPlan {
    /// One active variable is one model parameter on its constrained scale.
    Scalar {
        active: ActiveSlot,
        free: FreeSlot,
        model: ModelSlot,
    },
    /// A square joint map `q -> theta` replacing `k` free model parameters.
    Joint {
        map: Box<CompiledJointMap>,
        inputs: Vec<ActiveSlot>,
        free: Vec<FreeSlot>,
        outputs: Vec<ModelSlot>,
    },
}

/// The log determinants of one decoded point. A posterior density in `z` is
/// the density in model parameters times the exponential of their sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MappedPoint {
    /// `Σ log|dq/dz|` over the scalar constraint maps of the active variables.
    pub log_det_constraint: f64,
    /// `Σ log|det J_b(q_b)|` over the declared joint maps; zero when every
    /// block is scalar.
    pub log_det_joint: f64,
}

impl MappedPoint {
    /// The whole correction a density in `z` carries.
    pub fn log_det(&self) -> f64 {
        self.log_det_constraint + self.log_det_joint
    }
}

/// Outcome of decoding a proposal `z` into a model parameter vector.
#[derive(Clone, Debug, PartialEq)]
pub enum DecodeOutcome {
    /// Decoded inside every target's effective box and kind domain.
    Valid(MappedPoint),
    /// A joint-mapped target decoded inside its kind's full domain but outside
    /// its narrower fit/model box — exact rejection for PMMH/MH before
    /// evaluating the prior or running the particle filter.
    OutOfBox {
        map_name: String,
        target_name: String,
        value: f64,
        bounds: (f64, f64),
    },
    /// The scalar constraint map `C(z)` itself saturated a float64 endpoint
    /// (e.g. `sigmoid(40) == 1.0` or `exp(-800) == 0.0`) before `to_model` ran
    /// — not a map fault; samplers reject this proposal as zero density.
    CoordinateOverflow,
}

/// The map between a sampler's `z` and the model's parameter vector, for one
/// resolved fit. Immutable; a chain holds its own `z` and model vectors.
#[derive(Clone, Debug)]
pub struct ParameterPlan {
    n_free: usize,
    active: Vec<ActiveVariable>,
    blocks: Vec<BlockPlan>,
    /// Selected map names in canonical block order (empty for scalar plans).
    selected_maps: Vec<String>,
    /// Per-map runtime validation summaries collected at plan build time
    /// (empty for scalar plans).
    validation_stats: Vec<super::reparam::MapValidationStats>,
}

/// Per-method capabilities enforced when building a [`ParameterPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanCapabilities {
    /// Whether targets with bounds narrower than their kind's full range are
    /// admitted (exact out-of-box rejection: `true` for PMMH/MH, `false` for
    /// IF2/NLopt/PGAS).
    pub allow_boxed_targets: bool,
    /// Whether complete second derivatives of `to_model` are required
    /// (`true` for gradient samplers like PGAS/NUTS, `false` otherwise).
    pub require_second_derivs: bool,
}

impl PlanCapabilities {
    pub const PMMH_OR_MH: Self = Self {
        allow_boxed_targets: true,
        require_second_derivs: false,
    };
    pub const LIKELIHOOD_ONLY: Self = Self {
        allow_boxed_targets: false,
        require_second_derivs: false,
    };
    pub const GRADIENT_SAMPLER: Self = Self {
        allow_boxed_targets: false,
        require_second_derivs: true,
    };
    pub const PGAS_MH: Self = Self {
        allow_boxed_targets: false,
        require_second_derivs: false,
    };
}

/// Authoritative resolved placement of selected reparameterizations over an
/// ordered slice of free parameter names — shared between `ParameterPlan::build`
/// and CLI step/identity resolution so selection checks live in one place.
#[derive(Clone, Debug)]
pub struct ResolvedMapSelection<'a> {
    /// Selected maps in canonical order (by earliest target in `free_names`).
    pub ordered_maps: Vec<(usize, &'a ir::reparam::Reparameterization)>,
    /// Set of free-parameter indices replaced by a selected map.
    pub claimed_free: HashSet<usize>,
    /// Map from target name to the name of the selected map that covers it.
    pub target_to_map: HashMap<String, String>,
}

/// Validate and canonically order `selected_maps` against `model` and
/// `free_names`. This is the single source of truth for unknown-map,
/// duplicate-selection, fixed-target, overlap, and canonical earliest-target
/// ordering rules.
pub fn resolve_map_selection<'a>(
    model_maps: &'a [ir::reparam::Reparameterization],
    free_names: &[&str],
    selected_maps: &[String],
) -> Result<ResolvedMapSelection<'a>, String> {
    if selected_maps.is_empty() {
        return Ok(ResolvedMapSelection {
            ordered_maps: Vec::new(),
            claimed_free: HashSet::new(),
            target_to_map: HashMap::new(),
        });
    }

    let mut seen_selected: HashSet<&str> = HashSet::with_capacity(selected_maps.len());
    let catalog: HashMap<&str, &ir::reparam::Reparameterization> = model_maps
        .iter()
        .map(|rp| (rp.name.as_str(), rp))
        .collect();
    let mut chosen: Vec<&ir::reparam::Reparameterization> =
        Vec::with_capacity(selected_maps.len());
    for name in selected_maps {
        if !seen_selected.insert(name.as_str()) {
            return Err(format!(
                "reparameterization `{name}` is selected more than once"
            ));
        }
        let Some(&rp) = catalog.get(name.as_str()) else {
            let avail: Vec<&str> = model_maps
                .iter()
                .map(|r| r.name.as_str())
                .collect();
            let hint = if avail.is_empty() {
                "the model declares no `reparameterizations { ... }` blocks".to_string()
            } else {
                format!("declared maps: {}", avail.join(", "))
            };
            return Err(format!("unknown reparameterization `{name}` ({hint})"));
        };
        chosen.push(rp);
    }

    let free_idx: HashMap<&str, usize> = free_names
        .iter()
        .enumerate()
        .map(|(i, &n)| (n, i))
        .collect();

    let mut claimed_free: HashSet<usize> = HashSet::new();
    let mut target_to_map: HashMap<String, String> = HashMap::new();
    let mut ordered_maps: Vec<(usize, &'a ir::reparam::Reparameterization)> =
        Vec::with_capacity(chosen.len());

    for rp in chosen {
        let mut earliest_free = usize::MAX;
        for target in &rp.targets {
            let Some(&fi) = free_idx.get(target.as_str()) else {
                return Err(format!(
                    "Map `{}` requires all of [{}] free, but `{target}` is fixed in this fit. \
                     Remove the map from this fit or select a compatible one.",
                    rp.name,
                    rp.targets.join(", ")
                ));
            };
            if let Some(other) = target_to_map.get(target.as_str()) {
                return Err(format!(
                    "reparameterizations `{other}` and `{}` overlap on parameter `{target}`; \
                     selected maps must cover disjoint parameters",
                    rp.name
                ));
            }
            target_to_map.insert(target.clone(), rp.name.clone());
            claimed_free.insert(fi);
            earliest_free = earliest_free.min(fi);
        }
        ordered_maps.push((earliest_free, rp));
    }
    ordered_maps.sort_by_key(|(earliest, _)| *earliest);

    Ok(ResolvedMapSelection {
        ordered_maps,
        claimed_free,
        target_to_map,
    })
}

impl ParameterPlan {
    /// The plan in which every estimated parameter is its own active
    /// variable, in the order given.
    pub fn scalar(params: &[EstimatedParam]) -> Self {
        let active = params
            .iter()
            .map(|p| ActiveVariable {
                name: p.name.clone(),
                transform: p.transform,
                joint_coord: None,
            })
            .collect();
        let blocks = params
            .iter()
            .enumerate()
            .map(|(i, p)| BlockPlan::Scalar {
                active: ActiveSlot(i),
                free: FreeSlot(i),
                model: ModelSlot(p.index),
            })
            .collect();
        ParameterPlan {
            n_free: params.len(),
            active,
            blocks,
            selected_maps: Vec::new(),
            validation_stats: Vec::new(),
        }
    }

    /// Build a validated [`ParameterPlan`] for `params` with `selected_maps`
    /// resolved against `model.reparameterizations` under `caps`.
    pub fn build(
        params: &[EstimatedParam],
        model: &ir::Model,
        selected_maps: &[String],
        caps: PlanCapabilities,
    ) -> Result<Self, String> {
        if selected_maps.is_empty() {
            return Ok(Self::scalar(params));
        }

        let free_names: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
        let resolved = resolve_map_selection(&model.reparameterizations, &free_names, selected_maps)?;

        // Index free parameters by name -> (FreeSlot, &EstimatedParam).
        let free_by_name: HashMap<&str, (usize, &EstimatedParam)> = params
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name.as_str(), (i, p)))
            .collect();
        let param_kind_by_name: HashMap<&str, ParamKind> = model
            .parameters
            .iter()
            .map(|p| (p.name.as_str(), p.param_kind.unwrap_or(ParamKind::Real)))
            .collect();
        let constants: HashMap<&str, f64> = model
            .constants
            .iter()
            .map(|c| (c.name.as_str(), c.value))
            .collect();

        struct PendingJoint {
            earliest_free: usize,
            free_slots: Vec<FreeSlot>,
            model_slots: Vec<ModelSlot>,
            map: CompiledJointMap,
            stats: super::reparam::MapValidationStats,
        }
        let mut joints: Vec<PendingJoint> = Vec::with_capacity(resolved.ordered_maps.len());

        for (earliest_free, rp) in resolved.ordered_maps {
            let mut free_slots = Vec::with_capacity(rp.targets.len());
            let mut model_slots = Vec::with_capacity(rp.targets.len());
            let mut target_kinds = Vec::with_capacity(rp.targets.len());
            let mut target_boxes = Vec::with_capacity(rp.targets.len());

            for target in &rp.targets {
                let (fi, ep) = free_by_name[target.as_str()];
                free_slots.push(FreeSlot(fi));
                model_slots.push(ModelSlot(ep.index));
                let kind = *param_kind_by_name
                    .get(target.as_str())
                    .unwrap_or(&ParamKind::Real);
                target_kinds.push(kind);
                target_boxes.push(ep.bounds());
            }

            let compiled = CompiledJointMap::compile(rp, &constants, target_kinds, target_boxes)?;
            if !caps.allow_boxed_targets && compiled.any_target_boxed {
                let boxed_desc: Vec<String> = compiled
                    .targets
                    .iter()
                    .zip(compiled.target_kinds.iter())
                    .zip(compiled.target_boxes.iter())
                    .filter(|((_, &kind), &(lo, hi))| super::reparam::is_narrower_box(kind, lo, hi))
                    .map(|((t, &kind), &(lo, hi))| {
                        format!("`{t}` (kind `{}` boxed to [{lo}, {hi}])", kind.as_str())
                    })
                    .collect();
                return Err(format!(
                    "reparameterization `{}` cannot be used with this method because target(s) {} \
                     have bounds narrower than their kind's full range (exact out-of-box rejection \
                     is supported only for PMMH and MH)",
                    compiled.name,
                    boxed_desc.join(", ")
                ));
            }
            if caps.require_second_derivs {
                if let Some(reason) = &compiled.unsupported_second_deriv {
                    return Err(format!(
                        "reparameterization `{}` cannot be used with a gradient sampler: \
                         incomplete second derivatives for determinant gradient ({reason})",
                        compiled.name
                    ));
                }
            }

            // Validate on the design points generated from the target domains
            // and boxes; realised chain starts are checked after drawing via
            // `ParameterPlan::validate_starts`.
            let stats = compiled
                .validate_runtime(&[])
                .map_err(|e| e.to_string())?;

            joints.push(PendingJoint {
                earliest_free,
                free_slots,
                model_slots,
                map: compiled,
                stats,
            });
        }

        // Place each joint block at its earliest target's position in `params`,
        // leaving untouched parameters in their original relative order.
        let mut joint_at_earliest: HashMap<usize, PendingJoint> = joints
            .into_iter()
            .map(|j| (j.earliest_free, j))
            .collect();
        let claimed_free = resolved.claimed_free;

        let mut active = Vec::with_capacity(params.len());
        let mut blocks = Vec::new();
        let mut selected_order = Vec::new();
        let mut validation_stats = Vec::new();

        for (fi, ep) in params.iter().enumerate() {
            if let Some(pj) = joint_at_earliest.remove(&fi) {
                let mut inputs = Vec::with_capacity(pj.map.arity());
                for c in &pj.map.coordinates {
                    let slot = ActiveSlot(active.len());
                    inputs.push(slot);
                    active.push(ActiveVariable {
                        name: c.qualified_name.clone(),
                        transform: c.transform,
                        joint_coord: Some((pj.map.name.clone(), c.name.clone())),
                    });
                }
                selected_order.push(pj.map.name.clone());
                validation_stats.push(pj.stats);
                blocks.push(BlockPlan::Joint {
                    map: Box::new(pj.map),
                    inputs,
                    free: pj.free_slots,
                    outputs: pj.model_slots,
                });
            } else if !claimed_free.contains(&fi) {
                let slot = ActiveSlot(active.len());
                active.push(ActiveVariable {
                    name: ep.name.clone(),
                    transform: ep.transform,
                    joint_coord: None,
                });
                blocks.push(BlockPlan::Scalar {
                    active: slot,
                    free: FreeSlot(fi),
                    model: ModelSlot(ep.index),
                });
            }
        }

        debug_assert_eq!(active.len(), params.len());
        Ok(ParameterPlan {
            n_free: params.len(),
            active,
            blocks,
            selected_maps: selected_order,
            validation_stats,
        })
    }

    /// Per-map runtime validation statistics (points checked and largest
    /// round-trip error) in canonical block order.
    pub fn validation_stats(&self) -> &[super::reparam::MapValidationStats] {
        &self.validation_stats
    }

    /// Validate each realised chain start vector against every joint
    /// reparameterization block (conditions 1–6 and round-trip accuracy).
    /// Returns updated per-map validation statistics covering both the design
    /// points and every supplied chain start.
    pub fn validate_starts(
        &self,
        chain_vecs: &[&[f64]],
    ) -> Result<Vec<super::reparam::MapValidationStats>, String> {
        let mut out = Vec::with_capacity(self.selected_maps.len());
        for block in &self.blocks {
            if let BlockPlan::Joint { map, outputs, .. } = block {
                let extra: Vec<Vec<f64>> = chain_vecs
                    .iter()
                    .map(|vec| outputs.iter().map(|slot| vec[slot.0]).collect::<Vec<f64>>())
                    .filter(|vals| map.within_kind_domains(vals))
                    .collect();
                let stats = map.validate_runtime(&extra).map_err(|e| e.to_string())?;
                out.push(stats);
            }
        }
        Ok(out)
    }

    /// Whether this plan contains at least one joint reparameterization block.
    pub fn has_joint_blocks(&self) -> bool {
        !self.selected_maps.is_empty()
    }

    /// Selected map names in canonical block order.
    pub fn selected_maps(&self) -> &[String] {
        &self.selected_maps
    }

    /// The length of `z`.
    pub fn n_active(&self) -> usize {
        self.active.len()
    }

    /// The number of free model parameters, which is the number of priors a
    /// Bayesian target evaluates.
    pub fn n_free(&self) -> usize {
        self.n_free
    }

    /// The active variables, in the order of `z`.
    pub fn active(&self) -> &[ActiveVariable] {
        &self.active
    }

    /// The names of the active variables, in the order of `z`.
    pub fn active_names(&self) -> Vec<String> {
        self.active.iter().map(|v| v.name.clone()).collect()
    }

    /// Canonical plan fingerprint string for exact-resume verification:
    /// two plans match iff they have the same active variable names in order
    /// and the same selected map names.
    pub fn fingerprint(&self) -> String {
        format!(
            "maps=[{}];active=[{}]",
            self.selected_maps.join(","),
            self.active_names().join(",")
        )
    }

    /// Whether a free parameter of `model` sits outside the open interior of
    /// its domain (or on an endpoint where it has no finite `z`).
    pub fn on_an_end(&self, model: &[f64]) -> bool {
        self.blocks.iter().any(|b| match b {
            BlockPlan::Scalar { active, model: slot, .. } => {
                self.active[active.0].transform.on_an_end(model[slot.0])
            }
            BlockPlan::Joint { map, outputs, .. } => {
                let theta: Vec<f64> = outputs.iter().map(|s| model[s.0]).collect();
                if !map.within_boxes(&theta) {
                    return true;
                }
                map.encode(&theta).is_err()
            }
        })
    }

    /// `z` at a model point (fallible for joint maps whose `from_model` fails
    /// or lands outside a coordinate's domain).
    pub fn try_encode(&self, model: &[f64]) -> Result<Vec<f64>, String> {
        let mut z = vec![0.0; self.active.len()];
        for b in &self.blocks {
            match b {
                BlockPlan::Scalar { active, model: slot, .. } => {
                    z[active.0] = self.active[active.0].transform.forward(model[slot.0]);
                }
                BlockPlan::Joint { map, inputs, outputs, .. } => {
                    let theta: Vec<f64> = outputs.iter().map(|s| model[s.0]).collect();
                    let z_block = map.encode(&theta)?;
                    for (slot, val) in inputs.iter().zip(z_block.into_iter()) {
                        z[slot.0] = val;
                    }
                }
            }
        }
        Ok(z)
    }

    /// `z` at a model point (infallible convenience wrapper; panics only if a
    /// joint map's `from_model` fails on an unvalidated point).
    pub fn encode(&self, model: &[f64]) -> Vec<f64> {
        self.try_encode(model)
            .expect("ParameterPlan::encode called on a point outside the map domain")
    }

    /// Write the free parameters at `z` into `model`, leaving its fixed
    /// entries as they are, and return the log determinants at `z`.
    ///
    /// For a scalar-only plan this performs the exact same operations in the
    /// exact same order as the legacy per-parameter transform loop.
    pub fn decode(&self, z: &[f64], model: &mut [f64]) -> MappedPoint {
        debug_assert_eq!(z.len(), self.active.len());
        if !self.has_joint_blocks() {
            for b in &self.blocks {
                if let BlockPlan::Scalar { active, model: slot, .. } = *b {
                    model[slot.0] = self.active[active.0].transform.inverse(z[active.0]);
                }
            }
            return MappedPoint {
                log_det_constraint: self
                    .active
                    .iter()
                    .zip(z.iter())
                    .map(|(v, &zi)| v.transform.log_jacobian(zi))
                    .sum(),
                log_det_joint: 0.0,
            };
        }
        match self.decode_checked(z, model) {
            Ok(DecodeOutcome::Valid(mp)) => mp,
            Ok(DecodeOutcome::OutOfBox { map_name, target_name, value, bounds }) => {
                panic!(
                    "ParameterPlan::decode called on out-of-box point for `{map_name}.{target_name}` = {value} \
                     outside [{}, {}]; use decode_checked",
                    bounds.0, bounds.1
                );
            }
            Ok(DecodeOutcome::CoordinateOverflow) => {
                panic!("ParameterPlan::decode called on extreme z that saturated coordinate domain; use decode_checked");
            }
            Err(e) => panic!("ParameterPlan::decode failed: {e}"),
        }
    }

    /// Single shared decoding core for scalar + joint blocks.
    ///
    /// Order of checks on every joint target output `theta_i`:
    /// 1. Finiteness and full-kind open domain (`kind_domain(target_kinds[i])`):
    ///    a violation here is a map fault (`Err`), never misclassified as an
    ///    out-of-box rejection.
    /// 2. Narrower target box `(blo, bhi)`: when `theta_i` is strictly inside
    ///    its kind domain but outside a tighter fit/model box, returns
    ///    `Ok(DecodeOutcome::OutOfBox { ... })`.
    /// 3. When `need_jacobian` is true, factors `J(q)` by LU and accumulates
    ///    `log|det J|` and `sum log|C'_i(z_i)|`.
    fn decode_blocks(
        &self,
        z: &[f64],
        model: &mut [f64],
        skip_model_indices: &[usize],
        need_jacobian: bool,
    ) -> Result<DecodeOutcome, String> {
        debug_assert_eq!(z.len(), self.active.len());
        if !self.has_joint_blocks() && skip_model_indices.is_empty() && need_jacobian {
            return Ok(DecodeOutcome::Valid(self.decode(z, model)));
        }

        let mut log_det_joint = 0.0;
        for b in &self.blocks {
            match b {
                BlockPlan::Scalar { active, model: slot, .. } => {
                    if !skip_model_indices.contains(&slot.0) {
                        model[slot.0] = self.active[active.0].transform.inverse(z[active.0]);
                    }
                }
                BlockPlan::Joint { map, inputs, outputs, .. } => {
                    let k = map.arity();
                    let mut z_blk = vec![0.0; k];
                    for (j, slot) in inputs.iter().enumerate() {
                        z_blk[j] = z[slot.0];
                    }
                    let mut q_blk = vec![0.0; k];
                    map.constrain(&z_blk, &mut q_blk);
                    for (j, c) in map.coordinates.iter().enumerate() {
                        let (clo, chi) = super::reparam::kind_domain(c.kind);
                        if !super::reparam::in_open_domain(q_blk[j], clo, chi) {
                            return Ok(DecodeOutcome::CoordinateOverflow);
                        }
                    }
                    let mut theta_blk = vec![0.0; k];
                    map.eval_to_model(&q_blk, &mut theta_blk);

                    // 1. Check finiteness and full-kind domain FIRST (conditions 1–2):
                    //    leaving the target's kind domain is always a fatal map fault,
                    //    never silently counted as an out-of-box rejection.
                    // 2. Then check the tighter target box `(blo, bhi)` for exact
                    //    out-of-box rejection.
                    for (i, &val) in theta_blk.iter().enumerate() {
                        if !val.is_finite() {
                            return Err(format!(
                                "reparameterization `{}`: to_model produced non-finite `{}` = {val} at q = {q_blk:?}",
                                map.name, map.targets[i]
                            ));
                        }
                        let (klo, khi) = super::reparam::kind_domain(map.target_kinds[i]);
                        if !(val > klo && val < khi) {
                            return Err(format!(
                                "reparameterization `{}`: to_model produced `{}` = {val} outside kind domain ({klo}, {khi}) at q = {q_blk:?}",
                                map.name, map.targets[i]
                            ));
                        }
                        let (blo, bhi) = map.target_boxes[i];
                        if !(val > blo && val < bhi) {
                            return Ok(DecodeOutcome::OutOfBox {
                                map_name: map.name.clone(),
                                target_name: map.targets[i].clone(),
                                value: val,
                                bounds: (blo, bhi),
                            });
                        }
                    }

                    // Scatter decoded target values into model vector.
                    for (slot, &val) in outputs.iter().zip(theta_blk.iter()) {
                        model[slot.0] = val;
                    }

                    if need_jacobian {
                        let mut jac = vec![0.0; k * k];
                        map.eval_jacobian(&q_blk, &mut jac);
                        let lu = lu_factor(k, &jac).map_err(|e| {
                            format!(
                                "reparameterization `{}`: Jacobian factorization failed at q = {q_blk:?}: {e}",
                                map.name
                            )
                        })?;
                        log_det_joint += lu.log_abs_det;
                    }
                }
            }
        }

        let log_det_constraint = if need_jacobian {
            self.active
                .iter()
                .zip(z.iter())
                .map(|(v, &zi)| v.transform.log_jacobian(zi))
                .sum()
        } else {
            0.0
        };

        Ok(DecodeOutcome::Valid(MappedPoint {
            log_det_constraint,
            log_det_joint,
        }))
    }

    /// Checked decode for samplers: evaluates scalar and joint blocks,
    /// distinguishes out-of-box mapped targets ([`DecodeOutcome::OutOfBox`])
    /// from fatal map faults (`Err`), and returns both log determinants.
    pub fn decode_checked(
        &self,
        z: &[f64],
        model: &mut [f64],
    ) -> Result<DecodeOutcome, String> {
        self.decode_blocks(z, model, &[], true)
    }

    /// Decode `z` into `model` for likelihood-only evaluation (no Jacobian
    /// factorization).
    pub fn decode_model_only(&self, z: &[f64], model: &mut [f64]) -> Result<DecodeOutcome, String> {
        self.decode_blocks(z, model, &[], false)
    }

    /// On-acceptance round-trip verification (§4 condition 4) for every joint
    /// block, catching a two-branch map that leaves its principal branch during
    /// sampling.
    pub fn check_round_trip(&self, z: &[f64], model: &[f64]) -> Result<(), String> {
        for b in &self.blocks {
            if let BlockPlan::Joint { map, inputs, outputs, .. } = b {
                let k = map.arity();
                let mut z_blk = vec![0.0; k];
                for (j, slot) in inputs.iter().enumerate() {
                    z_blk[j] = z[slot.0];
                }
                let theta_blk: Vec<f64> = outputs.iter().map(|s| model[s.0]).collect();
                let _ = map.check_round_trip_z(&z_blk, &theta_blk)?;
            }
        }
        Ok(())
    }

    /// For each active slot `0..n_active`, the model parameter index if it is
    /// an untouched scalar block, or `None` if it is a joint-map coordinate.
    pub fn active_scalar_model_indices(&self) -> Vec<Option<usize>> {
        let mut out = vec![None; self.active.len()];
        for b in &self.blocks {
            if let BlockPlan::Scalar { active, model, .. } = *b {
                out[active.0] = Some(model.0);
            }
        }
        out
    }

    /// For each free parameter `0..n_free` (in `estimated_params` order), the
    /// active-slot index (or indices, for a joint block) that drive it.
    pub fn free_to_active_slots(&self) -> Vec<Vec<usize>> {
        let mut out = vec![Vec::new(); self.n_free];
        for b in &self.blocks {
            match b {
                BlockPlan::Scalar { active, free, .. } => {
                    out[free.0].push(active.0);
                }
                BlockPlan::Joint { inputs, free, .. } => {
                    let active_slots: Vec<usize> = inputs.iter().map(|s| s.0).collect();
                    for &fslot in free {
                        out[fslot.0] = active_slots.clone();
                    }
                }
            }
        }
        out
    }

    /// Decode `z` into `model` for likelihood-only evaluation, skipping any
    /// scalar block whose model slot is in `skip_model_indices` (used by IF2
    /// so simplex-group members stay managed by `SimplexGroup::perturb`).
    pub fn decode_model_only_skipping(
        &self,
        z: &[f64],
        model: &mut [f64],
        skip_model_indices: &[usize],
    ) -> Result<DecodeOutcome, String> {
        self.decode_blocks(z, model, skip_model_indices, false)
    }

    /// Whether any joint block has at least one boxed target parameter.
    pub fn has_boxed_joint_target(&self) -> bool {
        self.blocks.iter().any(|b| match b {
            BlockPlan::Scalar { .. } => false,
            BlockPlan::Joint { map, .. } => map.any_target_boxed,
        })
    }

    /// Prior points derived directly from a canonical `model` vector (used
    /// when reporting trace log-posterior for already-accepted canonical draws).
    pub fn prior_points_from_model(&self, model: &[f64]) -> Vec<PriorPoint> {
        let mut out = vec![PriorPoint::natural(f64::NAN); self.n_free];
        for b in &self.blocks {
            match b {
                BlockPlan::Scalar { active, free, model: mslot } => {
                    let z = self.active[active.0].transform.forward(model[mslot.0]);
                    out[free.0] = self.active[active.0].transform.prior_point(z);
                }
                BlockPlan::Joint { free, outputs, .. } => {
                    for (&fslot, &mslot) in free.iter().zip(outputs.iter()) {
                        out[fslot.0] = PriorPoint::natural(model[mslot.0]);
                    }
                }
            }
        }
        out
    }

    /// The point each prior is evaluated at, one per free parameter in the
    /// order of the fit's priors, using exact `z`-based logarithms for
    /// untouched scalar variables and canonical model values for joint-mapped
    /// targets.
    pub fn prior_points_at(&self, z: &[f64], model: &[f64]) -> Vec<PriorPoint> {
        let mut out = vec![PriorPoint::natural(f64::NAN); self.n_free];
        for b in &self.blocks {
            match b {
                BlockPlan::Scalar { active, free, .. } => {
                    out[free.0] = self.active[active.0].transform.prior_point(z[active.0]);
                }
                BlockPlan::Joint { free, outputs, .. } => {
                    for (&fslot, &mslot) in free.iter().zip(outputs.iter()) {
                        out[fslot.0] = PriorPoint::natural(model[mslot.0]);
                    }
                }
            }
        }
        out
    }

    /// Convenience wrapper for scalar-only callers (bit-identical to the
    /// original `ParameterPlan::prior_points`).
    pub fn prior_points(&self, z: &[f64]) -> Vec<PriorPoint> {
        debug_assert!(!self.has_joint_blocks(), "use prior_points_at for joint plans");
        self.blocks
            .iter()
            .map(|b| match *b {
                BlockPlan::Scalar { active, .. } => {
                    self.active[active.0].transform.prior_point(z[active.0])
                }
                BlockPlan::Joint { .. } => unreachable!("use prior_points_at for joint plans"),
            })
            .collect()
    }

    /// Pull back a model-scale gradient `grad_theta` (in free-parameter order,
    /// length `n_free`) to `grad_z` (in active-variable order, length
    /// `n_active`).
    ///
    /// - When `include_jacobian_grad == false` (MLE, e.g. NLopt L-BFGS):
    ///   `grad_z = C'(z) ⊙ (J(q)^T grad_theta)`.
    /// - When `include_jacobian_grad == true` (Bayesian target, e.g. PGAS/NUTS):
    ///   `grad_z = C'(z) ⊙ (J(q)^T grad_theta + r(q)) + ∇_z Σ log|C_i'(z_i)|`,
    ///   where `r_j = tr(J^{-1} ∂J/∂q_j)`.
    pub fn pullback(
        &self,
        z: &[f64],
        grad_theta: &[f64],
        include_jacobian_grad: bool,
    ) -> Result<Vec<f64>, String> {
        if z.len() != self.active.len() {
            return Err(format!(
                "pullback expected z of length {}, got {}",
                self.active.len(),
                z.len()
            ));
        }
        if grad_theta.len() != self.n_free {
            return Err(format!(
                "pullback expected grad_theta of length {}, got {}",
                self.n_free,
                grad_theta.len()
            ));
        }
        let mut grad_z = vec![0.0; self.active.len()];
        for b in &self.blocks {
            match b {
                BlockPlan::Scalar { active, free, .. } => {
                    let zi = z[active.0];
                    let v = &self.active[active.0];
                    let mut g = grad_theta[free.0] * v.transform.deriv(zi);
                    if include_jacobian_grad {
                        g += v.transform.jacobian_grad(zi);
                    }
                    grad_z[active.0] = g;
                }
                BlockPlan::Joint { map, inputs, free, .. } => {
                    let k = map.arity();
                    let mut z_blk = vec![0.0; k];
                    let mut c_prime = vec![0.0; k];
                    for (j, slot) in inputs.iter().enumerate() {
                        z_blk[j] = z[slot.0];
                        c_prime[j] = self.active[slot.0].transform.deriv(z_blk[j]);
                    }
                    let mut q_blk = vec![0.0; k];
                    map.constrain(&z_blk, &mut q_blk);
                    let mut jac = vec![0.0; k * k];
                    map.eval_jacobian(&q_blk, &mut jac);

                    // J^T * a
                    let mut jt_a = vec![0.0; k];
                    for col in 0..k {
                        let mut sum = 0.0;
                        for row in 0..k {
                            sum += jac[row * k + col] * grad_theta[free[row].0];
                        }
                        jt_a[col] = sum;
                    }

                    if include_jacobian_grad {
                        let lu = lu_factor(k, &jac).map_err(|e| {
                            format!(
                                "reparameterization `{}`: pullback LU failed at q = {q_blk:?}: {e}",
                                map.name
                            )
                        })?;
                        let w_inv_t = lu.solve_transpose_identity();
                        let r_det = map.determinant_grad(&q_blk, &w_inv_t)?;
                        for (j, slot) in inputs.iter().enumerate() {
                            grad_z[slot.0] = c_prime[j] * (jt_a[j] + r_det[j])
                                + self.active[slot.0].transform.jacobian_grad(z_blk[j]);
                        }
                    } else {
                        for (j, slot) in inputs.iter().enumerate() {
                            grad_z[slot.0] = c_prime[j] * jt_a[j];
                        }
                    }
                }
            }
        }
        Ok(grad_z)
    }

    /// `z` for a chain resumed from a saved state: the saved value of each
    /// active variable the state names, and the encoding of `model` for one
    /// it does not. A state whose names and values disagree in length is not
    /// used at all.
    pub fn restore(&self, saved_names: &[String], saved_z: &[f64], model: &[f64]) -> Vec<f64> {
        let mut z = self.encode(model);
        if saved_names.is_empty() || saved_names.len() != saved_z.len() {
            return z;
        }
        let saved: HashMap<&str, f64> = saved_names
            .iter()
            .zip(saved_z.iter())
            .map(|(name, &v)| (name.as_str(), v))
            .collect();
        for (zi, v) in z.iter_mut().zip(self.active.iter()) {
            if let Some(&s) = saved.get(v.name.as_str()) {
                *zi = s;
            }
        }
        z
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Vec<EstimatedParam> {
        vec![
            EstimatedParam {
                name: "rate".into(),
                index: 2,
                initial: 0.3,
                transform: Transform::for_domain(0.0, f64::INFINITY, true).unwrap(),
            },
            EstimatedParam {
                name: "prob".into(),
                index: 0,
                initial: 0.4,
                transform: Transform::for_domain(0.0, 1.0, false).unwrap(),
            },
        ]
    }

    /// A scalar plan is the per-parameter transforms: the same z, the same
    /// model values, the same log Jacobian sum and the same prior points.
    #[test]
    fn scalar_plan_reproduces_the_per_parameter_transforms() {
        let ps = params();
        let plan = ParameterPlan::scalar(&ps);
        let model = vec![0.4, 7.0, 0.3];

        let z = plan.encode(&model);
        let expected_z: Vec<f64> = ps.iter().map(|p| p.to_transformed(model[p.index])).collect();
        assert_eq!(z, expected_z);

        let z_new = vec![-1.25, 0.75];
        let mut decoded = model.clone();
        let point = plan.decode(&z_new, &mut decoded);
        assert_eq!(decoded[2], ps[0].from_transformed(z_new[0]));
        assert_eq!(decoded[0], ps[1].from_transformed(z_new[1]));
        assert_eq!(decoded[1], 7.0, "a fixed entry is left as it was");
        let expected_jac: f64 = ps.iter().zip(&z_new).map(|(p, &zi)| p.log_jacobian(zi)).sum();
        assert_eq!(point.log_det_constraint, expected_jac);
        assert_eq!(point.log_det_joint, 0.0);
        assert_eq!(point.log_det(), expected_jac);

        let points = plan.prior_points(&z_new);
        // Compared as text: a prior point holds NaN where a logarithm does not
        // apply, and NaN is not equal to itself.
        for ((p, &zi), got) in ps.iter().zip(&z_new).zip(&points) {
            assert_eq!(format!("{got:?}"), format!("{:?}", p.prior_point(zi)));
        }
    }

    /// A saved state restores by name, whatever order it was saved in, and a
    /// variable it lacks is encoded from the model point.
    #[test]
    fn restore_reads_saved_values_by_name() {
        let ps = params();
        let plan = ParameterPlan::scalar(&ps);
        let model = vec![0.4, 7.0, 0.3];
        let encoded = plan.encode(&model);

        let z = plan.restore(&["prob".into(), "rate".into()], &[9.0, 8.0], &model);
        assert_eq!(z, vec![8.0, 9.0]);

        let z = plan.restore(&["prob".into()], &[9.0], &model);
        assert_eq!(z, vec![encoded[0], 9.0]);

        let z = plan.restore(&[], &[], &model);
        assert_eq!(z, encoded);
    }
}
