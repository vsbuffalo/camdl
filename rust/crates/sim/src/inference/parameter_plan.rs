//! The correspondence between the vector a sampler moves in and the model's
//! parameters.
//!
//! A sampler proposes in an unconstrained real vector z, one entry per
//! *active variable*. The model is evaluated at its own parameter vector,
//! which also holds the fixed values. A [`ParameterPlan`] owns the map
//! between the two: [`ParameterPlan::encode`] takes a model point to z,
//! [`ParameterPlan::decode`] takes z to a model point and returns the log
//! determinants a posterior density in z carries.
//!
//! Each active variable is one free model parameter under its scalar
//! constraint map ([`Transform`]). The design this is the first step of, in
//! which a block of active variables can stand for a block of model
//! parameters through a declared map, is
//! `docs/dev/proposals/2026-12-14-fit-parameterizations.md` §5.
//!
//! The two index spaces are distinct types, [`ActiveSlot`] and
//! [`ModelSlot`], so that an entry of z cannot index the model vector.

use super::prior::PriorPoint;
use super::types::{EstimatedParam, Transform};

/// The position of a parameter in the full model vector, fixed values
/// included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelSlot(usize);

/// The position of an active variable in z.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveSlot(usize);

/// One entry of z: its name in reports and saved states, and the scalar map
/// from z onto its domain.
#[derive(Clone, Debug)]
pub struct ActiveVariable {
    pub name: String,
    pub transform: Transform,
}

/// How one group of active variables determines one group of model
/// parameters.
#[derive(Clone, Debug)]
enum BlockPlan {
    /// One active variable is one model parameter on its constrained scale.
    Scalar { active: ActiveSlot, model: ModelSlot },
}

/// The log determinants of one decoded point. A posterior density in z is the
/// density in model parameters times the exponential of their sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MappedPoint {
    /// Σ log|dq/dz| over the scalar constraint maps of the active variables.
    pub log_det_constraint: f64,
    /// log|det| of the declared maps from active variables to model
    /// parameters; zero when every block is scalar.
    pub log_det_joint: f64,
}

impl MappedPoint {
    /// The whole correction a density in z carries.
    pub fn log_det(&self) -> f64 {
        self.log_det_constraint + self.log_det_joint
    }
}

/// The map between a sampler's z and the model's parameter vector, for one
/// resolved fit. Immutable; a chain holds its own z and model vectors.
#[derive(Clone, Debug)]
pub struct ParameterPlan {
    active: Vec<ActiveVariable>,
    blocks: Vec<BlockPlan>,
}

impl ParameterPlan {
    /// The plan in which every estimated parameter is its own active
    /// variable, in the order given.
    pub fn scalar(params: &[EstimatedParam]) -> Self {
        let active = params
            .iter()
            .map(|p| ActiveVariable { name: p.name.clone(), transform: p.transform })
            .collect();
        let blocks = params
            .iter()
            .enumerate()
            .map(|(i, p)| BlockPlan::Scalar { active: ActiveSlot(i), model: ModelSlot(p.index) })
            .collect();
        ParameterPlan { active, blocks }
    }

    /// The length of z.
    pub fn n_active(&self) -> usize {
        self.active.len()
    }

    /// The number of free model parameters, which is the number of priors a
    /// Bayesian target evaluates.
    pub fn n_free(&self) -> usize {
        self.blocks.len()
    }

    /// The active variables, in the order of z.
    pub fn active(&self) -> &[ActiveVariable] {
        &self.active
    }

    /// The names of the active variables, in the order of z.
    pub fn active_names(&self) -> Vec<String> {
        self.active.iter().map(|v| v.name.clone()).collect()
    }

    /// Whether a free parameter of `model` sits exactly on an end of its
    /// domain, where it has no finite z.
    pub fn on_an_end(&self, model: &[f64]) -> bool {
        self.blocks.iter().any(|b| match *b {
            BlockPlan::Scalar { active, model: slot } => {
                self.active[active.0].transform.on_an_end(model[slot.0])
            }
        })
    }

    /// z at a model point.
    pub fn encode(&self, model: &[f64]) -> Vec<f64> {
        let mut z = vec![0.0; self.active.len()];
        for b in &self.blocks {
            match *b {
                BlockPlan::Scalar { active, model: slot } => {
                    z[active.0] = self.active[active.0].transform.forward(model[slot.0]);
                }
            }
        }
        z
    }

    /// Write the free parameters at `z` into `model`, leaving its fixed
    /// entries as they are, and return the log determinants at `z`.
    pub fn decode(&self, z: &[f64], model: &mut [f64]) -> MappedPoint {
        debug_assert_eq!(z.len(), self.active.len());
        for b in &self.blocks {
            match *b {
                BlockPlan::Scalar { active, model: slot } => {
                    model[slot.0] = self.active[active.0].transform.inverse(z[active.0]);
                }
            }
        }
        MappedPoint {
            log_det_constraint: self
                .active
                .iter()
                .zip(z.iter())
                .map(|(v, &zi)| v.transform.log_jacobian(zi))
                .sum(),
            log_det_joint: 0.0,
        }
    }

    /// The point each prior is evaluated at, one per free parameter in the
    /// order of the fit's priors, with the logarithms a prior needs taken
    /// from z where the scalar map gives them exactly.
    pub fn prior_points(&self, z: &[f64]) -> Vec<PriorPoint> {
        self.blocks
            .iter()
            .map(|b| match *b {
                BlockPlan::Scalar { active, .. } => {
                    self.active[active.0].transform.prior_point(z[active.0])
                }
            })
            .collect()
    }

    /// z for a chain resumed from a saved state: the saved value of each
    /// active variable the state names, and the encoding of `model` for one
    /// it does not. A state whose names and values disagree in length is not
    /// used at all.
    pub fn restore(&self, saved_names: &[String], saved_z: &[f64], model: &[f64]) -> Vec<f64> {
        let mut z = self.encode(model);
        if saved_names.is_empty() || saved_names.len() != saved_z.len() {
            return z;
        }
        let saved: std::collections::HashMap<&str, f64> = saved_names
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
