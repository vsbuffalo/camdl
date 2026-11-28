use serde::{Deserialize, Serialize};
use crate::expr::Expr;

/// What a lookup does with an index outside the table: the runtime refuses it
/// with an error. There is no clamping or wrapping policy, because silent
/// extrapolation or wrapping would hide a modelling error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OobPolicy {
    Error,
}

/// Source of table values.
///
/// - `Inline`: values resolved at compile time and embedded in the IR.
/// - `External`: values must be supplied at runtime via `--table name=file`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TableSource {
    /// `{"values": [...]}` — compile-time values
    Inline { values: Vec<Expr> },
    /// `{"external": "name", "shape": [{"dim": "patch", "levels": 3}]}` —
    /// values supplied when the model is run (`--table name=FILE`, or
    /// `[data.tables]` in a fit config). `shape` is the declaration's axes in
    /// order: the bound file must hold exactly one number per cell, the
    /// product of the levels (`cli::external_inputs::bind`).
    External { external: String, shape: Vec<TableAxis> },
}

/// One axis of a table declaration: its dimension and that dimension's
/// number of levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableAxis {
    pub dim:    String,
    pub levels: usize,
}

impl TableSource {
    pub fn values(&self) -> Option<&[Expr]> {
        match self {
            TableSource::Inline { values } => Some(values),
            TableSource::External { .. } => None,
        }
    }

    pub fn external_name(&self) -> Option<&str> {
        match self {
            TableSource::External { external, .. } => Some(external),
            TableSource::Inline { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Table {
    pub name:          String,
    #[serde(flatten)]
    pub source:        TableSource,
    pub out_of_bounds: OobPolicy,
    /// The dimensional kind of every cell, when the declaration gives one
    /// (the vocabulary of `Parameter::param_kind`: `"rate"`, `"probability"`,
    /// `"positive"`, `"count"`, `"real"`). Absent means dimensionless cells.
    /// The OCaml dimension checker uses it; the Rust runtime carries it
    /// through serde and the model hash, and does not read it when
    /// simulating.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell_kind:     Option<String>,
}
