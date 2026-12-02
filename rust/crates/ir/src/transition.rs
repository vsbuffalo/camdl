use std::collections::HashMap;
use serde::{Deserialize, Serialize};
use serde::ser::SerializeMap;
use serde::de::{MapAccess, Visitor};
use std::fmt;
use crate::expr::Expr;
use crate::deriv::DerivEntry;

/// A single `(compartment_name, delta)` stoichiometry entry.
/// Serialises as a two-element JSON array: `["S", -1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoichiometryEntry(pub String, pub i64);

/// Advisory metadata — the runtime ignores this; it exists for tooling and
/// human readers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionMetadata {
    pub origin_kind:        Option<String>,
    pub source_compartment: Option<String>,
    pub dest_compartment:   Option<String>,
}

/// One nominal axis of a [`NoiseProcess::JointGamma`]: its label, declared
/// dimension name, and ordered levels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoiseAxis {
    pub label:  String,
    pub dim:    String,
    pub levels: Vec<String>,
}

/// One independent latent gamma component of a [`NoiseProcess::JointGamma`].
///
/// Over a substep of duration `dt`, component `s` has variance fraction
/// `w_s = fraction ∈ [0, 1]` and contributes a single draw
/// `H_s ~ Gamma(shape = w_s * dt / σ², scale = σ² / dt)` to every output index
/// in `consumers` (strictly increasing 0-based indices into `outputs`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GammaComponent {
    pub name:      String,
    pub fraction:  Expr,
    pub consumers: Vec<usize>,
}

/// How a [`NoiseProcess::JointGamma`] obtains its sparse variance allocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum VarianceAllocation {
    /// Compiled sparse list of independent gamma components.
    Components { components: Vec<GammaComponent> },
    /// Runtime-bound `external(...)` probability table lowered at
    /// `CompiledModel::new`.
    ExternalTable { table: String },
}

/// One environmental gamma white-noise process declared in `noise {}`.
///
/// Either an independent single-output driver (`IndependentGamma`) or a joint
/// correlated multi-output process (`JointGamma`) whose outputs share sparse
/// independent gamma components with common marginal intensity `σ²`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NoiseProcess {
    /// One independent unit-mean gamma white-noise driver.
    ///
    /// Over a substep of duration `dt`, the runtime draws one multiplier
    /// `G ~ Gamma(shape = dt/σ², scale = σ²/dt)` per particle and applies it
    /// to every transition whose [`DrawMethod::SharedOverdispersed`] names
    /// `name`.
    IndependentGamma {
        name: String,
        sigma_sq: Expr,
        /// `∂σ²/∂param` for each parameter (empty ⇒ not computed; absent key ⇒ zero).
        #[serde(default, skip_serializing_if = "HashMap::is_empty")]
        sigma_sq_grad: HashMap<String, DerivEntry>,
    },
    /// One joint correlated gamma white-noise process with sparse independent
    /// gamma components and common marginal intensity `sigma_sq` (dim T).
    JointGamma {
        name: String,
        output_axes: Vec<NoiseAxis>,
        outputs: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        component_axis: Option<NoiseAxis>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_table: Option<String>,
        sigma_sq: Expr,
        allocation: VarianceAllocation,
    },
}

impl NoiseProcess {
    /// The declared process name (for `IndependentGamma`, also its sole output name).
    pub fn name(&self) -> &str {
        match self {
            NoiseProcess::IndependentGamma { name, .. } => name,
            NoiseProcess::JointGamma { name, .. } => name,
        }
    }

    /// Output driver names produced by this process, in deterministic order.
    pub fn outputs(&self) -> &[String] {
        match self {
            NoiseProcess::IndependentGamma { name, .. } => std::slice::from_ref(name),
            NoiseProcess::JointGamma { outputs, .. } => outputs,
        }
    }

    /// The process's marginal intensity `σ²` expression.
    pub fn sigma_sq(&self) -> &Expr {
        match self {
            NoiseProcess::IndependentGamma { sigma_sq, .. } => sigma_sq,
            NoiseProcess::JointGamma { sigma_sq, .. } => sigma_sq,
        }
    }
}

/// How event counts are drawn for this transition.
///
/// Rate wrappers (`overdispersed`, `deterministic`) are compiler-recognized
/// forms in the DSL, not general-purpose functions. They are not composable
/// — `overdispersed(deterministic(rate), σ²)` is meaningless and rejected.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum DrawMethod {
    /// Standard Poisson draw: count ~ Poisson(rate × dt).
    /// Default for all transitions.
    #[default]
    Poisson,
    /// Multiplicative Gamma-Poisson (He et al. 2010):
    /// G ~ Gamma(dt/σ², σ²/dt), count ~ Poisson(rate × G × dt).
    /// Var[count] = mean + mean² · σ²/dt (quadratic scaling).
    ///
    /// `sigma_sq_grad` is the `∂σ²/∂param` map for each estimated parameter
    /// (empty ⇒ not computed; absent key ⇒ zero), carried beside its
    /// expression as a `Diffable` carries its gradient. The overdispersion
    /// argument's counterpart of the transition `rate_grad`.
    Overdispersed { sigma_sq: Expr, sigma_sq_grad: HashMap<String, DerivEntry> },
    /// Multiplicative Gamma-Poisson sharing the realization of the named
    /// output driver produced by `Model::noise_processes`.
    SharedOverdispersed { driver: String },
    /// Deterministic rounding: count = nearbyint(rate × dt).
    /// Used for demographic flows where Poisson noise is unphysical
    /// (e.g., constant immigration into a large population).
    Deterministic,
}

// Hand-written serde for `DrawMethod`, because the derive cannot express this
// shape. `Poisson` and `Deterministic` are bare strings; `Overdispersed` is the
// object `{"overdispersed": <σ² expr>}`, with the σ² expression as the bare
// value, and carries its gradient under a sibling key `"overdispersed_grad"`
// that appears only when non-empty; `SharedOverdispersed` is
// `{"shared_overdispersed": "<driver>"}`. Distinct keys, with no shape-sniffing,
// keep the OCaml↔Rust round trip unambiguous.
impl Serialize for DrawMethod {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            DrawMethod::Poisson => s.serialize_str("poisson"),
            DrawMethod::Deterministic => s.serialize_str("deterministic"),
            DrawMethod::Overdispersed { sigma_sq, sigma_sq_grad } => {
                let n = if sigma_sq_grad.is_empty() { 1 } else { 2 };
                let mut m = s.serialize_map(Some(n))?;
                m.serialize_entry("overdispersed", sigma_sq)?;
                if !sigma_sq_grad.is_empty() {
                    m.serialize_entry("overdispersed_grad", sigma_sq_grad)?;
                }
                m.end()
            }
            DrawMethod::SharedOverdispersed { driver } => {
                let mut m = s.serialize_map(Some(1))?;
                m.serialize_entry("shared_overdispersed", driver)?;
                m.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for DrawMethod {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct DrawMethodVisitor;
        impl<'de> Visitor<'de> for DrawMethodVisitor {
            type Value = DrawMethod;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("\"poisson\", \"deterministic\", an overdispersed object, or a shared_overdispersed object")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<DrawMethod, E> {
                match v {
                    "poisson" => Ok(DrawMethod::Poisson),
                    "deterministic" => Ok(DrawMethod::Deterministic),
                    other => Err(E::custom(format!(
                        "unknown draw_method \"{other}\" (expected \"poisson\" or \"deterministic\")"
                    ))),
                }
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<DrawMethod, A::Error> {
                let mut sigma_sq: Option<Expr> = None;
                let mut sigma_sq_grad: HashMap<String, DerivEntry> = HashMap::new();
                let mut has_overdispersed_grad = false;
                let mut shared_driver: Option<String> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "overdispersed" => sigma_sq = Some(map.next_value()?),
                        "overdispersed_grad" => {
                            has_overdispersed_grad = true;
                            sigma_sq_grad = map.next_value()?;
                        }
                        "shared_overdispersed" => shared_driver = Some(map.next_value()?),
                        other => {
                            return Err(serde::de::Error::custom(format!(
                                "unexpected draw_method key \"{other}\""
                            )))
                        }
                    }
                }
                match (sigma_sq, shared_driver) {
                    (Some(_), Some(_)) => Err(serde::de::Error::custom(
                        "draw_method cannot carry both \"overdispersed\" and \"shared_overdispersed\"",
                    )),
                    (None, Some(driver)) => {
                        if has_overdispersed_grad {
                            return Err(serde::de::Error::custom(
                                "draw_method \"shared_overdispersed\" cannot carry \"overdispersed_grad\"",
                            ));
                        }
                        Ok(DrawMethod::SharedOverdispersed { driver })
                    }
                    (Some(sigma_sq), None) => Ok(DrawMethod::Overdispersed { sigma_sq, sigma_sq_grad }),
                    (None, None) => Err(serde::de::Error::custom(
                        "draw_method object missing \"overdispersed\" or \"shared_overdispersed\" key",
                    )),
                }
            }
        }
        d.deserialize_any(DrawMethodVisitor)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transition {
    pub name:           String,
    pub stoichiometry:  Vec<StoichiometryEntry>,
    pub rate:           Expr,
    pub metadata:       Option<TransitionMetadata>,
    /// How event counts are drawn. Defaults to Poisson.
    #[serde(default, skip_serializing_if = "is_poisson")]
    pub draw_method:    DrawMethod,
    /// ∂rate/∂param for each estimated parameter, classified `Grad | Unsupported`
    /// (see [`crate::deriv`]). Populated by the OCaml autodiff pass; empty (and
    /// omitted) if not computed, absent key ⇒ zero. A coefficient that affects
    /// the rate but whose derivative is not emitted (a Periodic forcing's
    /// values or period, a `lag`, a table value at a non-constant index) is
    /// serialized as an `Unsupported` entry, which the fit-time gate refuses
    /// for a gradient-based fit. A parameter in structural data is the compile
    /// error E600 and does not reach here.
    #[serde(default, skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub rate_grad:      crate::deriv::ParamGradMap,
    /// ∂rate/∂compartment for each compartment the rate depends on, classified
    /// `Grad | Unsupported`: the entries of `J_x` for the ODE forward
    /// sensitivities. Keyed by compartment, hence the distinct
    /// [`crate::deriv::CompGradMap`] type, which the parameter resolver does not
    /// accept. Populated by the OCaml `WrtPop` autodiff pass; empty (and
    /// omitted) when the compile emits no state gradients (`camdlc
    /// --no-state-grad`), absent key ⇒ zero.
    #[serde(default, skip_serializing_if = "crate::deriv::CompGradMap::is_empty")]
    pub rate_state_grad: crate::deriv::CompGradMap,
    /// Lineage annotation for `#[lineage]` transitions. `None` for ordinary
    /// transitions (the common case), and omitted from the JSON then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage:        Option<TransitionLineage>,
}

fn is_poisson(m: &DrawMethod) -> bool {
    matches!(m, DrawMethod::Poisson)
}

/// Lineage (individual-sampling) annotation for a `#[lineage]` transition.
///
/// Emitted by the OCaml compiler for transitions marked `#[lineage]` that
/// pass the linear-in-parents check. `None` on [`Transition::lineage`] for
/// ordinary transitions.
///
/// `parent_pool_weights` is the linear decomposition of the rate over parent
/// pools: `(parent_compartment, per_pool_weight_expr)` pairs. For `β·S·I/N`
/// with parent `I` this is `[("I", β·S/N)]`. The runtime samples parent pool
/// `b` with probability ∝ `weight_b · count_b`, then samples uniformly within
/// the chosen pool. The weight is a frozen coefficient at the event instant
/// (normalizers like `1/N` are evaluated at the current state), so it does
/// not itself depend linearly on the parent count — that dependence has been
/// factored out into the per-pool entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionLineage {
    pub is_lineage_event:    bool,
    /// `(compartment, weight_expr)` pairs. Serialised as a JSON array of
    /// two-element `[name, expr]` arrays to mirror the OCaml side.
    pub parent_pool_weights: Vec<(String, Expr)>,
}

#[cfg(test)]
mod draw_method_tests {
    use super::*;
    use crate::deriv::{DerivEntry, UnsupportedReason};
    use crate::expr::Expr;

    /// Empty `sigma_sq_grad` ⇒ the shape `{"overdispersed": <expr>}`, with the σ²
    /// value as the bare expression.
    #[test]
    fn overdispersed_empty_grad_is_byte_stable() {
        let dm = DrawMethod::Overdispersed {
            sigma_sq: Expr::param("sigma_se"),
            sigma_sq_grad: HashMap::new(),
        };
        assert_eq!(
            serde_json::to_string(&dm).unwrap(),
            r#"{"overdispersed":{"param":"sigma_se"}}"#
        );
        // Bare strings for the unit variants.
        assert_eq!(serde_json::to_string(&DrawMethod::Poisson).unwrap(), r#""poisson""#);
        assert_eq!(serde_json::to_string(&DrawMethod::Deterministic).unwrap(), r#""deterministic""#);
    }

    /// Non-empty grad ⇒ adjacent sibling key `overdispersed_grad`; the round-trip
    /// recovers both fields.
    #[test]
    fn overdispersed_with_grad_round_trips() {
        let mut grad = HashMap::new();
        grad.insert("k".to_string(), DerivEntry::Grad(Expr::const_(1.0)));
        let dm = DrawMethod::Overdispersed { sigma_sq: Expr::param("s"), sigma_sq_grad: grad };
        assert_eq!(
            serde_json::to_string(&dm).unwrap(),
            r#"{"overdispersed":{"param":"s"},"overdispersed_grad":{"k":{"grad":{"const":1.0}}}}"#
        );
        let back: DrawMethod = serde_json::from_str(&serde_json::to_string(&dm).unwrap()).unwrap();
        assert_eq!(dm, back);

        // An Unsupported entry survives too.
        let mut g2 = HashMap::new();
        g2.insert("p".to_string(), DerivEntry::Unsupported {
            node: "lag".into(), code: UnsupportedReason::Lag,
        });
        let dm2 = DrawMethod::Overdispersed { sigma_sq: Expr::param("s"), sigma_sq_grad: g2 };
        let back2: DrawMethod = serde_json::from_str(&serde_json::to_string(&dm2).unwrap()).unwrap();
        assert_eq!(dm2, back2);
    }

    #[test]
    fn draw_method_units_round_trip() {
        for dm in [DrawMethod::Poisson, DrawMethod::Deterministic] {
            let back: DrawMethod = serde_json::from_str(&serde_json::to_string(&dm).unwrap()).unwrap();
            assert_eq!(dm, back);
        }
    }

    #[test]
    fn shared_overdispersed_round_trips_and_rejects_mixed_keys() {
        let dm = DrawMethod::SharedOverdispersed { driver: "env_child".to_string() };
        let json = serde_json::to_string(&dm).unwrap();
        assert_eq!(json, r#"{"shared_overdispersed":"env_child"}"#);
        let back: DrawMethod = serde_json::from_str(&json).unwrap();
        assert_eq!(dm, back);

        // Mixed overdispersed + shared_overdispersed must be rejected.
        let mixed = r#"{"overdispersed":{"const":0.1},"shared_overdispersed":"env_child"}"#;
        assert!(serde_json::from_str::<DrawMethod>(mixed).is_err());

        // shared_overdispersed + overdispersed_grad must be rejected.
        let mixed_grad = r#"{"shared_overdispersed":"env_child","overdispersed_grad":{}}"#;
        assert!(serde_json::from_str::<DrawMethod>(mixed_grad).is_err());
    }
}
