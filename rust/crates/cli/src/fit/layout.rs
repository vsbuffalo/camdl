//! Parameter layout and complete chain-vector instantiation for fitting and
//! profiling.
//!
//! Separates a model's parameter partition ([`ParameterLayout`]: fixed,
//! estimated, and swept indices) from a chain's realised parameter vector
//! ([`ChainVector`]). Estimated and swept parameters remain unbound when the
//! runtime model is constructed (`CompiledModel::with_unbound`); [`ParameterLayout::instantiate`]
//! is the sole constructor of a complete numerical parameter vector.

use std::collections::{HashMap, HashSet};
use std::ops::Deref;

use sim::inference::types::{EstimatedParam, Transform};

use super::chain_starts::ChainStart;

/// Specification of one estimated parameter: its model slot, its search-box
/// transform, and its optional written start (`[estimate.<p>] start = X`).
#[derive(Debug, Clone)]
pub struct EstimatedSpec {
    pub name: String,
    pub index: usize,
    pub transform: Transform,
    pub written_start: Option<f64>,
}

impl EstimatedSpec {
    /// The search bounds `(lo, hi)` of this parameter's transform.
    pub fn bounds(&self) -> (f64, f64) {
        self.transform.bounds()
    }

    /// Map a natural-scale parameter value into the unconstrained coordinate.
    pub fn to_transformed(&self, x: f64) -> f64 {
        self.transform.forward(x)
    }

    /// Map an unconstrained value back to the natural scale.
    pub fn from_transformed(&self, z: f64) -> f64 {
        self.transform.inverse(z)
    }

    /// Prior evaluation point at unconstrained coordinate `z`.
    pub fn prior_point(&self, z: f64) -> sim::inference::prior::PriorPoint {
        self.transform.prior_point(z)
    }

    /// Convert to a `sim::inference::types::EstimatedParam` carrying an
    /// explicit realised initial value (e.g. from a chain start).
    pub fn with_initial(&self, initial: f64) -> EstimatedParam {
        EstimatedParam {
            name: self.name.clone(),
            index: self.index,
            initial,
            transform: self.transform,
        }
    }

    /// Structural `EstimatedParam` view for consumers that read only `name`,
    /// `index`, and `transform` (never `initial`). `initial` is `f64::NAN` as
    /// a diagnostic marker so no consumer can silently rely on an implicit
    /// start.
    pub fn structural_param(&self) -> EstimatedParam {
        self.with_initial(f64::NAN)
    }
}

/// Specification of one swept (focal) parameter in `profile`.
#[derive(Debug, Clone)]
pub struct SweptSpec {
    pub name: String,
    pub index: usize,
}

/// Values for swept parameters at one profile grid point. Empty in `fit run`.
#[derive(Debug, Clone, Default)]
pub struct GridPoint {
    values: HashMap<String, f64>,
}

impl GridPoint {
    /// An empty grid point (for `fit run`, which has no swept parameters).
    pub fn empty() -> Self {
        Self { values: HashMap::new() }
    }

    /// Construct a grid point from `(param_name, value)` pairs.
    pub fn from_pairs(pairs: impl IntoIterator<Item = (String, f64)>) -> Self {
        Self { values: pairs.into_iter().collect() }
    }
}

/// Errors from constructing a [`ParameterLayout`] or instantiating a
/// [`ChainVector`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StartError {
    /// Layout indices overlap, do not cover `0..n_params`, or lie out of range.
    InvalidLayout(String),
    /// A fixed parameter value is non-finite.
    NonFiniteFixed { name: String, value: String },
    /// `start` is missing a value for an estimated parameter.
    MissingEstimated { name: String },
    /// `start` names a parameter that is not in the estimated set.
    UnexpectedEstimated { name: String },
    /// `point` is missing a value for a swept parameter.
    MissingSwept { name: String },
    /// `point` names a parameter that is not in the swept set.
    UnexpectedSwept { name: String },
    /// A realised estimated or swept parameter value is not finite.
    NonFiniteValue { name: String, value: String },
}

impl std::fmt::Display for StartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StartError::InvalidLayout(msg) => write!(f, "invalid parameter layout: {msg}"),
            StartError::NonFiniteFixed { name, value } => {
                write!(f, "fixed parameter `{name}` has non-finite value {value}")
            }
            StartError::MissingEstimated { name } => {
                write!(f, "chain start is missing estimated parameter `{name}`")
            }
            StartError::UnexpectedEstimated { name } => {
                write!(f, "chain start supplies `{name}`, which is not an estimated parameter")
            }
            StartError::MissingSwept { name } => {
                write!(f, "grid point is missing swept parameter `{name}`")
            }
            StartError::UnexpectedSwept { name } => {
                write!(f, "grid point supplies `{name}`, which is not a swept parameter")
            }
            StartError::NonFiniteValue { name, value } => {
                write!(f, "parameter `{name}` has non-finite start value {value}")
            }
        }
    }
}

impl std::error::Error for StartError {}

/// One chain's complete parameter vector, every slot finite.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainVector(Vec<f64>);

impl ChainVector {
    pub fn as_slice(&self) -> &[f64] {
        &self.0
    }

    pub fn into_vec(self) -> Vec<f64> {
        self.0
    }
}

impl AsRef<[f64]> for ChainVector {
    fn as_ref(&self) -> &[f64] {
        &self.0
    }
}

impl Deref for ChainVector {
    type Target = [f64];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// A model's parameters partitioned into fixed, estimated, and swept sets.
/// Built once; every parameter index in `0..n_params` belongs to exactly one
/// of the three sets.
#[derive(Debug, Clone)]
pub struct ParameterLayout {
    fixed: Vec<(usize, f64)>,
    estimated: Vec<EstimatedSpec>,
    swept: Vec<SweptSpec>,
    n_params: usize,
    param_names: Vec<String>,
}

impl ParameterLayout {
    /// Construct and validate a partition of `param_names` (`n_params = param_names.len()`).
    /// Refuses out-of-range indices, overlapping sets, uncovered indices, and
    /// non-finite fixed values.
    pub fn new(
        param_names: Vec<String>,
        fixed: Vec<(usize, f64)>,
        estimated: Vec<EstimatedSpec>,
        swept: Vec<SweptSpec>,
    ) -> Result<Self, StartError> {
        let n_params = param_names.len();
        let mut seen = vec![false; n_params];

        let mut claim = |idx: usize, set: &str| -> Result<(), StartError> {
            if idx >= n_params {
                return Err(StartError::InvalidLayout(format!(
                    "{set} index {idx} out of range (n_params = {n_params})"
                )));
            }
            if seen[idx] {
                return Err(StartError::InvalidLayout(format!(
                    "parameter `{}` (index {idx}) appears more than once across fixed/estimated/swept",
                    param_names[idx]
                )));
            }
            seen[idx] = true;
            Ok(())
        };

        for &(idx, val) in &fixed {
            claim(idx, "fixed")?;
            if !val.is_finite() {
                return Err(StartError::NonFiniteFixed {
                    name: param_names[idx].clone(),
                    value: val.to_string(),
                });
            }
        }
        for spec in &estimated {
            claim(spec.index, "estimated")?;
        }
        for spec in &swept {
            claim(spec.index, "swept")?;
        }

        let missing: Vec<&str> = seen
            .iter()
            .enumerate()
            .filter_map(|(i, &covered)| (!covered).then_some(param_names[i].as_str()))
            .collect();
        if !missing.is_empty() {
            return Err(StartError::InvalidLayout(format!(
                "parameter(s) not covered by fixed/estimated/swept: {}",
                missing.join(", ")
            )));
        }

        Ok(ParameterLayout {
            fixed,
            estimated,
            swept,
            n_params,
            param_names,
        })
    }

    /// Sorted indices of all unbound parameters (`estimated ∪ swept`), passed
    /// to `CompiledModel::with_unbound`.
    pub fn unbound_indices(&self) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .estimated
            .iter()
            .map(|s| s.index)
            .chain(self.swept.iter().map(|s| s.index))
            .collect();
        out.sort_unstable();
        out
    }

    pub fn fixed(&self) -> &[(usize, f64)] {
        &self.fixed
    }

    pub fn estimated(&self) -> &[EstimatedSpec] {
        &self.estimated
    }

    pub fn swept(&self) -> &[SweptSpec] {
        &self.swept
    }

    pub fn n_params(&self) -> usize {
        self.n_params
    }

    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// Fixed `(name, value)` pairs in model declaration order.
    pub fn fixed_named(&self) -> Vec<(&str, f64)> {
        self.fixed
            .iter()
            .map(|&(idx, val)| (self.param_names[idx].as_str(), val))
            .collect()
    }

    /// Instantiate a complete parameter vector from fixed values plus
    /// `est_values` parallel to `self.estimated()` (for `swept.is_empty()`,
    /// e.g. assembling a winner / MAP / posterior vector from fixed + estimated
    /// coordinates).
    pub fn vector_with_estimated(&self, est_values: &[f64]) -> Result<ChainVector, StartError> {
        if !self.swept.is_empty() {
            return Err(StartError::InvalidLayout(
                "vector_with_estimated requires no swept parameters; use instantiate with a GridPoint".into(),
            ));
        }
        if est_values.len() != self.estimated.len() {
            return Err(StartError::InvalidLayout(format!(
                "expected {} estimated values, got {}",
                self.estimated.len(),
                est_values.len()
            )));
        }
        let mut vec = vec![f64::NAN; self.n_params];
        for &(idx, val) in &self.fixed {
            vec[idx] = val;
        }
        for (spec, &val) in self.estimated.iter().zip(est_values) {
            if !val.is_finite() {
                return Err(StartError::NonFiniteValue {
                    name: spec.name.clone(),
                    value: val.to_string(),
                });
            }
            vec[spec.index] = val;
        }
        Ok(ChainVector(vec))
    }

    /// Structural `EstimatedParam` list (each `.initial = NaN`) for consumers
    /// that read only parameter names, indices, and transforms.
    pub fn structural_estimated_params(&self) -> Vec<EstimatedParam> {
        self.estimated.iter().map(EstimatedSpec::structural_param).collect()
    }

    /// Build a chain's realised `Vec<EstimatedParam>` by populating `.initial`
    /// from `start`.
    pub fn estimated_params_for(&self, start: &ChainStart) -> Result<Vec<EstimatedParam>, StartError> {
        let mut out = Vec::with_capacity(self.estimated.len());
        for spec in &self.estimated {
            let &v = start
                .values
                .get(&spec.name)
                .ok_or_else(|| StartError::MissingEstimated { name: spec.name.clone() })?;
            if !v.is_finite() {
                return Err(StartError::NonFiniteValue {
                    name: spec.name.clone(),
                    value: v.to_string(),
                });
            }
            out.push(spec.with_initial(v));
        }
        Ok(out)
    }

    /// Instantiate one complete parameter vector from fixed values, `start`
    /// (for estimated parameters), and `point` (for swept parameters).
    ///
    /// Fails if `start` lacks an estimated name, `point` lacks a swept name,
    /// either names a parameter of another set, or any value is not finite.
    pub fn instantiate(
        &self,
        start: &ChainStart,
        point: &GridPoint,
    ) -> Result<ChainVector, StartError> {
        let est_names: HashSet<&str> = self.estimated.iter().map(|s| s.name.as_str()).collect();
        for name in start.values.keys() {
            if !est_names.contains(name.as_str()) {
                return Err(StartError::UnexpectedEstimated { name: name.clone() });
            }
        }
        let swept_names: HashSet<&str> = self.swept.iter().map(|s| s.name.as_str()).collect();
        for name in point.values.keys() {
            if !swept_names.contains(name.as_str()) {
                return Err(StartError::UnexpectedSwept { name: name.clone() });
            }
        }

        let mut vec = vec![f64::NAN; self.n_params];
        for &(idx, val) in &self.fixed {
            vec[idx] = val;
        }
        for spec in &self.estimated {
            let &val = start
                .values
                .get(&spec.name)
                .ok_or_else(|| StartError::MissingEstimated { name: spec.name.clone() })?;
            if !val.is_finite() {
                return Err(StartError::NonFiniteValue {
                    name: spec.name.clone(),
                    value: val.to_string(),
                });
            }
            vec[spec.index] = val;
        }
        for spec in &self.swept {
            let &val = point
                .values
                .get(&spec.name)
                .ok_or_else(|| StartError::MissingSwept { name: spec.name.clone() })?;
            if !val.is_finite() {
                return Err(StartError::NonFiniteValue {
                    name: spec.name.clone(),
                    value: val.to_string(),
                });
            }
            vec[spec.index] = val;
        }
        debug_assert!(vec.iter().all(|v| v.is_finite()));
        Ok(ChainVector(vec))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::chain_starts::InitSource;

    fn sample_layout() -> ParameterLayout {
        ParameterLayout::new(
            vec!["fixed_p".into(), "beta".into(), "gamma".into(), "focal".into()],
            vec![(0, 0.5)],
            vec![
                EstimatedSpec {
                    name: "beta".into(),
                    index: 1,
                    transform: Transform::Interval { lo: 0.0, hi: 2.0 },
                    written_start: Some(0.3),
                },
                EstimatedSpec {
                    name: "gamma".into(),
                    index: 2,
                    transform: Transform::Interval { lo: 0.0, hi: 1.0 },
                    written_start: None,
                },
            ],
            vec![SweptSpec { name: "focal".into(), index: 3 }],
        )
        .expect("valid layout")
    }

    fn start_map(pairs: &[(&str, f64)]) -> ChainStart {
        ChainStart {
            chain_id: 0,
            values: pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect(),
            source: InitSource::WrittenStart,
        }
    }

    #[test]
    fn instantiate_checks_completeness_disjointness_and_finiteness() {
        let layout = sample_layout();
        let good_start = start_map(&[("beta", 0.4), ("gamma", 0.2)]);
        let good_point = GridPoint::from_pairs([("focal".into(), 1.5)]);
        let v = layout.instantiate(&good_start, &good_point).expect("instantiates");
        assert_eq!(v.as_slice(), &[0.5, 0.4, 0.2, 1.5]);

        // Missing estimated name.
        let missing_est = start_map(&[("beta", 0.4)]);
        assert_eq!(
            layout.instantiate(&missing_est, &good_point),
            Err(StartError::MissingEstimated { name: "gamma".into() })
        );

        // Missing swept name.
        assert_eq!(
            layout.instantiate(&good_start, &GridPoint::empty()),
            Err(StartError::MissingSwept { name: "focal".into() })
        );

        // Name from another set in start.
        let extra_est = start_map(&[("beta", 0.4), ("gamma", 0.2), ("fixed_p", 0.9)]);
        assert_eq!(
            layout.instantiate(&extra_est, &good_point),
            Err(StartError::UnexpectedEstimated { name: "fixed_p".into() })
        );

        // Name from another set in grid point.
        let extra_pt = GridPoint::from_pairs([("focal".into(), 1.5), ("beta".into(), 0.1)]);
        assert_eq!(
            layout.instantiate(&good_start, &extra_pt),
            Err(StartError::UnexpectedSwept { name: "beta".into() })
        );

        // Non-finite values.
        let nan_start = start_map(&[("beta", f64::NAN), ("gamma", 0.2)]);
        assert!(matches!(
            layout.instantiate(&nan_start, &good_point),
            Err(StartError::NonFiniteValue { ref name, .. }) if name == "beta"
        ));
        let inf_point = GridPoint::from_pairs([("focal".into(), f64::INFINITY)]);
        assert!(matches!(
            layout.instantiate(&good_start, &inf_point),
            Err(StartError::NonFiniteValue { ref name, .. }) if name == "focal"
        ));
    }

    #[test]
    fn constructor_refuses_overlapping_and_non_covering_index_sets() {
        // Overlapping index 1 in fixed and estimated.
        let overlap = ParameterLayout::new(
            vec!["a".into(), "b".into()],
            vec![(0, 1.0), (1, 2.0)],
            vec![EstimatedSpec {
                name: "b".into(),
                index: 1,
                transform: Transform::Identity,
                written_start: None,
            }],
            vec![],
        );
        assert!(matches!(overlap, Err(StartError::InvalidLayout(_))));

        // Missing index 1.
        let uncovered = ParameterLayout::new(
            vec!["a".into(), "b".into()],
            vec![(0, 1.0)],
            vec![],
            vec![],
        );
        assert!(matches!(uncovered, Err(StartError::InvalidLayout(_))));

        // Out-of-range index.
        let oor = ParameterLayout::new(
            vec!["a".into()],
            vec![(0, 1.0)],
            vec![],
            vec![SweptSpec { name: "ghost".into(), index: 5 }],
        );
        assert!(matches!(oor, Err(StartError::InvalidLayout(_))));
    }
}
