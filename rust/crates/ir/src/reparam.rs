//! Fit reparameterizations compiled into the IR (`reparameterizations { ... }`).
//!
//! Each [`Reparameterization`] maps a square block of local coordinates `q`
//! onto scalar model parameters `theta` (`to_model`), provides the inverse
//! (`from_model`), and carries the symbolic Jacobian `J_{ij} = dR_i / dq_j`
//! plus sparse upper-triangular second derivatives `d^2 R_i / (dq_l dq_w)` for
//! gradient-based samplers.
//!
//! Declared maps are part of the IR catalog (`Model::reparameterizations`, a
//! required field in IR 0.55+), but they are excluded from the scientific model
//! hash (`model_ir_hash`) and the run store's compiled-model part: selecting a
//! map is a fit-method choice, not a change to the scientific model.

use serde::{Deserialize, Serialize};

use crate::expr::{BinOp, UnOp};
use crate::parameter::ParamKind;

/// A pure, scoped expression inside a [`Reparameterization`]: arithmetic and
/// smooth elementary functions over local input slots (`Var`) and model
/// constants (`ConstRef`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapExpr {
    Const(f64),
    /// 0-based index into `coordinates` (for `to_model`, `jacobian`,
    /// `second_derivatives`) or into `targets` (for `from_model`).
    Var(usize),
    /// 0-based index into `to_model_shared` or `from_model_shared` (strictly
    /// acyclic: entry `i` may only reference `Shared(j)` with `j < i`).
    Shared(usize),
    /// Reference to a declared model constant in `Model::constants`.
    ConstRef(String),
    BinOp(MapBinOp),
    UnOp(MapUnOp),
    /// Emitted only by symbolic differentiation of `Pow` (`f > 0` guard).
    Cond(MapCond),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MapBinOp {
    pub op: BinOp,
    pub left: Box<MapExpr>,
    pub right: Box<MapExpr>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MapUnOp {
    pub op: UnOp,
    pub arg: Box<MapExpr>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MapCond {
    pub pred: Box<MapExpr>,
    pub then: Box<MapExpr>,
    #[serde(rename = "else")]
    pub else_: Box<MapExpr>,
}

/// One coordinate declared inside a reparameterization's `coordinates { }`
/// block. Not a model parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MapCoordinate {
    pub local_id: usize,
    pub name: String,
    pub kind: ParamKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimension: Option<(i32, i32)>,
}

/// One entry `J_{ij} = dR_i / dq_j` of a reparameterization's Jacobian matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapDerivative {
    Zero,
    Expr(MapExpr),
}

/// One second-derivative entry `d^2 R_row / (dq_col dq_wrt)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MapSecondDerivEntry {
    Expr(MapExpr),
    Unsupported(String),
}

/// Sparse upper-triangular (`col <= wrt`) non-zero second derivative of
/// `to_model`. Omitted triples are structurally zero.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MapSecondDeriv {
    pub row: usize,
    pub col: usize,
    pub wrt: usize,
    pub deriv: MapSecondDerivEntry,
}

/// One declared parameter change of variables from `reparameterizations { }`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reparameterization {
    pub name: String,
    pub targets: Vec<String>,
    pub coordinates: Vec<MapCoordinate>,
    pub to_model_shared: Vec<MapExpr>,
    pub to_model: Vec<MapExpr>,
    pub from_model_shared: Vec<MapExpr>,
    pub from_model: Vec<MapExpr>,
    pub jacobian: Vec<Vec<MapDerivative>>,
    pub second_derivatives: Vec<MapSecondDeriv>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reparam_wire_format_roundtrips_ocaml_shape() {
        let json = r#"{
            "name": "total_and_share",
            "targets": ["d_E", "d_I"],
            "coordinates": [
                {"local_id": 0, "name": "total", "kind": "duration"},
                {"local_id": 1, "name": "share", "kind": "probability", "dimension": [0, 0]}
            ],
            "to_model_shared": [],
            "to_model": [
                {"bin_op": {"op": "mul", "left": {"var": 0}, "right": {"var": 1}}},
                {"bin_op": {"op": "mul", "left": {"var": 0}, "right": {"bin_op": {"op": "sub", "left": {"const": 1.0}, "right": {"var": 1}}}}}
            ],
            "from_model_shared": [],
            "from_model": [
                {"bin_op": {"op": "add", "left": {"var": 0}, "right": {"var": 1}}},
                {"bin_op": {"op": "div", "left": {"var": 0}, "right": {"bin_op": {"op": "add", "left": {"var": 0}, "right": {"var": 1}}}}}
            ],
            "jacobian": [
                [{"expr": {"var": 1}}, {"expr": {"var": 0}}],
                [{"expr": {"bin_op": {"op": "sub", "left": {"const": 1.0}, "right": {"var": 1}}}}, {"expr": {"un_op": {"op": "neg", "arg": {"var": 0}}}}]
            ],
            "second_derivatives": [
                {"row": 0, "col": 0, "wrt": 1, "deriv": {"expr": {"const": 1.0}}},
                {"row": 1, "col": 0, "wrt": 1, "deriv": {"expr": {"const": -1.0}}}
            ]
        }"#;
        let parsed: Reparameterization = serde_json::from_str(json).expect("valid JSON");
        assert_eq!(parsed.name, "total_and_share");
        assert_eq!(parsed.targets, vec!["d_E", "d_I"]);
        assert_eq!(parsed.coordinates.len(), 2);
        assert_eq!(parsed.second_derivatives.len(), 2);
        let re = serde_json::to_string(&parsed).unwrap();
        let reparsed: Reparameterization = serde_json::from_str(&re).unwrap();
        assert_eq!(parsed, reparsed);
    }
}
