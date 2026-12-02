use serde::{Deserialize, Serialize};
use crate::expr::Expr;
use crate::parameter::ParamKind;

/// Whether one cell of a table holds a single value or a variable-length list.
/// Shared with the `declared` crate so there is one definition.
pub use declared::CellCount;

/// What a lookup does with an index outside the table: the runtime refuses it
/// with an error. There is no clamping or wrapping policy, because silent
/// extrapolation or wrapping would hide a modelling error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OobPolicy {
    Error,
}

/// One axis of a table declaration: its label (for file column headers and
/// named lookups), its declared dimension name, and its ordered levels (covers
/// both stratifying and non-stratifying dimensions; must match
/// `Model.model_structure.dimensions` when stratifying).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableAxis {
    pub label:  String,
    pub dim:    String,
    pub levels: Vec<String>,
}

/// Fallback for cells absent from a bound external file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TableDefault {
    /// Scalar fallback in the table's declared unit (same scale as file cells;
    /// an `instant` date default is resolved to model time with `scale = 1.0`).
    Value(f64),
    /// Empty list fallback for an indexed list table (`default = []`).
    EmptyList,
}

/// Metadata for a table whose values are read when the model is run
/// (`--table NAME=FILE` or `[data.tables] NAME = "FILE"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalTable {
    pub external: String,
    pub cell:     CellCount,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default:  Option<TableDefault>,
    pub scale:    f64,
    /// Unread column headers explicitly acknowledged with `ignore = [...]`
    /// when a column shares a name with a declared dimension not on this table.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ignore:   Vec<String>,
    /// All declared dimension names of the model (stratifying and
    /// non-stratifying) for the unread dimension-column check at bind time.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declared_dimensions: Vec<String>,
}

/// Where a table's values live and how many values each cell holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TableValues {
    /// One value per cell, row-major (last axis varies fastest).
    Scalars(Vec<Expr>),
    /// A list per cell: cell `i` is `values[offsets[i]..offsets[i + 1]]`.
    Lists { offsets: Vec<usize>, values: Vec<Expr> },
    /// Read when the model is run; `bind` replaces this with `Scalars` or
    /// `Lists` before `CompiledModel::new`.
    External(ExternalTable),
}

impl TableValues {
    /// Flat scalar values if this is an already-bound scalar table.
    pub fn scalars(&self) -> Option<&[Expr]> {
        match self {
            TableValues::Scalars(values) => Some(values),
            TableValues::Lists { .. } | TableValues::External(_) => None,
        }
    }

    /// The external input name if this table has not yet been bound.
    pub fn external_name(&self) -> Option<&str> {
        match self {
            TableValues::External(e) => Some(e.external.as_str()),
            TableValues::Scalars(_) | TableValues::Lists { .. } => None,
        }
    }

    /// True if this table holds variable-length lists per cell (whether
    /// already populated or external with `CellCount::Many`).
    pub fn is_lists(&self) -> bool {
        matches!(
            self,
            TableValues::Lists { .. } | TableValues::External(ExternalTable { cell: CellCount::Many, .. })
        )
    }
}

/// Whether `v` is finite and lies within the range of value kind `kind`
/// (spec §4.1): `[0, ∞)` for `Rate`, `Positive`, `Count`, `Duration`;
/// `[0, 1]` for `Probability`; any finite number for `Real` and `Instant`.
pub fn kind_accepts_value(kind: ParamKind, v: f64) -> bool {
    if !v.is_finite() {
        return false;
    }
    match kind {
        ParamKind::Rate | ParamKind::Positive | ParamKind::Count | ParamKind::Duration => v >= 0.0,
        ParamKind::Probability => (0.0..=1.0).contains(&v),
        ParamKind::Real | ParamKind::Instant => true,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Table {
    pub name:          String,
    pub axes:          Vec<TableAxis>,
    /// The declared value kind of every cell. Reuses the shared `ParamKind`
    /// enum (used across parameters, constants, observation columns, and
    /// table cells; worth renaming to `ValueKind` in a dedicated cleanup).
    pub kind:          ParamKind,
    pub values:        TableValues,
    pub out_of_bounds: OobPolicy,
}
